"""Rows of the allocator-class smoke (self_host_native_alloc_bounded_smoke.py): the default-profile programs that have no
fixture file (generated_row), the rows of the ret0 opt-in and the planted changes of its --mutant mode (MUTANTS, and
MUTANT_ROWS: the rows each change must turn red). The tables of the last two and the bounded cases are data:
testdata/native_alloc_optin_rows.tsv, native_alloc_mutants.tsv, native_alloc_bounded_cases.tsv. Imported by that smoke; not a gate.
Also the native_opt Full note rule of the identity tool (full_note_facts, with its planted self-test) and the
native_opt speed gates of that tool (speed_ratio: instructions:u and the self-compile cost row; speed_cycles: cycles:u
on a quiet core against the floor file, with their planted controls).
"""

from concurrent.futures import ThreadPoolExecutor
import collections
import hashlib
import math
import os
import pathlib
import re
import statistics
import struct
import subprocess
import tempfile
import time

from _selfhost_sources import (_REPO, COMPILER_COMPONENTS, FROZEN_SEED, capture_bundle, note_desc,
                               self_mode_image, start_child)

# The ret0 OPT-IN (SEAT_RULING_CLOSE_ALL section 1): the return-0 form of a user allocation call (nb_alloc_select.mind, flags
# bit 5) is on only for a source whose leading `//` block holds the exact line RET0_LINE (and no bump line). Every other image
# keeps the 0.10.4 stop at every site. NOLINE: prefix of the twin of a ret0 row read without the line; LINE_PREFIX: prefix of
# a bounded case that is a fixture with the line added (no fixture file holds the line).
RET0_LINE = "// mind: native_alloc = ret0\n"
# The parts behind the register seam of nb_emit_core.mind: an encoder table unit that takes the seam takes them too.
SEAM_PARTS = ("nb_opt_level.mind", "nb_opt_home.mind", "nb_opt_regs.mind", "nb_opt_lsra_scan.mind", "nb_opt_lsra_check.mind", "nb_opt_lsra.mind")
BUMP_LINE = "// mind: native_alloc = bump\n"
NOLINE, LINE_PREFIX = "nol_", "line_"
_DATA = pathlib.Path(__file__).resolve().parent / "testdata"
_DEFAULT_FIX = _DATA / "native_alloc_default"


def without_hash(exe: pathlib.Path, tmp: pathlib.Path) -> pathlib.Path:
    """A copy of image `exe` in which its headers and the 32 bytes of its note hash are zero: a listing of the whole file
    reads both as code, a hash spells any register, and the size of a segment spells a call."""
    data, note = exe.read_bytes(), note_desc(exe.read_bytes())
    out = tmp / "without_hash.bin"
    head = 64 + 56 * int.from_bytes(data[56:58], "little")
    data = bytes(head) + data[head:]
    out.write_bytes(data.replace(note[1], bytes(32)) if note else data)
    return out


def order_problems(order: list[str], listing: str) -> list[str]:
    """objdump_order of a row: each text is in the listing, in this order. A text that stands N times needs N places."""
    at = [([-1] + [m.start() for m in re.finditer(re.escape(t), listing)] + [-1] * len(order))[order[:i].count(t) + 1] for i, t in enumerate(order)]
    return [f"objdump order {order} at {at}"] if -1 in at or at != sorted(at) else []


def loop_problems(want: dict, listing: str) -> list[str]:
    """objdump_loop of a row: a loop is the code from the target of a jump back to that jump. The smallest one that matches
    `with` holds each text of `inside`; each text of `before` stands in front of it and not in it."""
    code = [(int(m[1], 16), m[2]) for m in re.finditer(r"^\s*([0-9a-f]+):\t[0-9a-f ]+\t(.*)$", listing, re.M)] if want else []
    back = [(int(j[1], 16), a) for a, t in code if (j := re.match(r"j\w+\s+0x([0-9a-f]+)", t)) and int(j[1], 16) <= a]
    held = [(hi - lo, lo, t) for lo, hi in back if re.search(want["with"], t := "\n".join(t for a, t in code if lo <= a <= hi))]
    _, lo, body = min(held, default=(0, 0, ""))
    front = "\n".join(t for a, t in code if a < lo)
    bad = [f"objdump loop: none with {want['with']!r}"] if want and not held else [f"objdump loop at {lo:#x} lacks {t!r}" for t in want.get("inside", []) if t not in body]
    return bad + [f"objdump loop at {lo:#x} {why} {t!r}" for t in want.get("before", []) for why, no in (("holds", t in body), ("has not in front", t not in front)) if no]


def _tsv(name: str, macros: dict | None = None) -> list[list[str]]:
    """Rows of testdata/NAME.tsv: tab-separated, a line that starts with `#` is a comment, `\\n \\r \\t \\\\` escape a field,
    `@NAME@` is a `macro` row of the file (or an entry of `macros`) and stays as it is when it names neither."""
    macros, rows = dict(macros or {}), []
    for line in (_DATA / name).read_text().split("\n"):
        if line and line[0] != "#":
            row = [re.sub(r"\\(.)", lambda m: {"n": "\n", "r": "\r", "t": "\t"}.get(m[1], m[1]), c) for c in line.split("\t")]
            row = [re.sub(r"@(\w+)@", lambda m: macros.get(m[1], m[0]), c) for c in row]
            if row[0] == "macro":
                macros[row[1]] = row[2]
            else:
                rows.append(row)
    return rows


_O = _tsv("native_alloc_optin_rows.tsv", {"RET0": RET0_LINE, "BUMP": BUMP_LINE})
CTL_SOURCES = {n: (r[0], (cls, int(rc))) for k, n, cls, rc, *r in _O if k == "src"}  # controls of the line: name -> (source, row)
FIXTURE_TWINS = {n: (cls, int(rc)) for k, n, cls, rc, *_ in _O if k == "twin"}  # default fixtures that carry the line, read without it
TWIN_STDOUT = {r[1]: b"." * int(r[4]) for r in _O if r[0] == "twin" and int(r[4])}  # the stop comes at the same block count
UNITS = {n: ((cls, int(rc)), r[0].split(","), r[1]) for k, n, cls, rc, *r in _O if k == "unit"}  # fns of nb_alloc_select.mind + a driver
CTX_PROGRAM = next(row[4] for row in _O if row[0] == "ctx").encode()  # the program of the emission-context image rows
# bounded-profile cases (testdata/native_alloc_bounded/): name -> (exit, stdout, portable). 70 prints the exhaustion line.
CASES = {n: (int(rc), out.encode(), p == "1") for n, rc, out, p in _tsv("native_alloc_bounded_cases.tsv")}
# default-profile rows with a fixture file or a generated source: name -> (class, exit status, stdout, arguments, MLIR leg too)
BASE_ROWS = {n: (cls, int(rc), bytes.fromhex(so[4:]) if so[:4] == "hex:" else b"." * int(so[2:]) if so[:2] == ".*" else so.encode(),
                 tuple(args.split(",")) if args else (), p == "1") for n, cls, rc, so, args, p in _tsv("native_alloc_default_rows.tsv")}


def optin_rows(ret0_rows: dict) -> dict:
    """The twins of the ret0 rows without the line (the 0.10.4 result: the stop, exit 70),
    the control rows of the line and the unit rows."""
    twins = {NOLINE + n: (cls, 70) for n, (cls, _) in ret0_rows.items()}
    return {**twins, **FIXTURE_TWINS, **{n: row for n, (_, row) in CTL_SOURCES.items()}, **{n: u[0] for n, u in UNITS.items()}}


def optin_source(name: str, ret0_row, src_dir: pathlib.Path) -> bytes:
    """Source of a twin (`ret0_row(name, line)` builds the base row), of a control row or of a unit row (from `src_dir`)."""
    if name in CTL_SOURCES:
        return CTL_SOURCES[name][0].encode()
    if name in UNITS:
        return (_extract_fns((src_dir / "nb_alloc_select.mind").read_text(), UNITS[name][1]) + UNITS[name][2]).encode()
    if name in FIXTURE_TWINS:
        return (_DEFAULT_FIX / f"{name[len(NOLINE):]}.mind").read_bytes().replace(RET0_LINE.encode(), b"", 1)
    return ret0_row(name[len(NOLINE):], False)


# --- generated default-profile rows (no fixture file: a formatter would drop a CR, and a repeated literal is built here) ---

def _extract_fns(src: str, names) -> str:
    """Top-level `pub fn NAME(` ... first column-0 `}` for each name."""
    lines, out = src.splitlines(), []
    for name in names:
        hits = [i for i, row in enumerate(lines) if row.startswith(f"pub fn {name}(")]
        if len(hits) != 1:
            raise KeyError(f"{name}: {len(hits)} definitions")
        end = next(j for j in range(hits[0], len(lines)) if lines[j] == "}")
        out.append("\n".join(lines[hits[0]:end + 1]))
    return "\n".join(out) + "\n"


_WALK_AST = (
    "ast_kind", "ast_span_lo", "ast_span_hi", "ast_child0", "ast_child1", "ast_child2", "ast_aux",
    "ast_int_lit", "ast_ident", "ast_binop", "ast_call", "ast_fn_def", "ast_let", "ast_return",
    "ast_block", "ast_paren", "ast_struct_lit", "ast_neg", "ast_not", "ast_if", "ast_field",
    "ast_while", "ast_assign", "ast_break", "ast_continue", "ast_cast", "ast_array_lit",
    "ast_index", "ast_index_assign", "ast_enum_ctor", "ast_addr_of", "ast_deref",
    "ast_deref_assign", "ast_field_assign",
)
_WALK_SEL = (
    "nbas_is_free", "nbas_enqueue", "nbas_call_at", "nbas_node", "nbas_list", "nbas_block",
    "nbas_if", "nbas_expr", "nbas_stmt", "nbas_fn", "nbas_step_a", "nbas_step_b",
    "nbas_phase_a", "nbas_qlen", "nbas_phase_b", "nbas_zero", "nbas_walk", "nbas_phase_b_if",
)
_WALK_DEPTH = ("nbad_deeper", "nbad_is_realloc", "nbad_hit", "nbad_entry", "nbad_entry_fn", "nbad_entry_depth")
# The driver's own image is BUMP: the free sits in the walked tree, not in a loop of this source.
# Names in the buffer: main / step1 / __mind_free. Dirt of word 1 covers the mark nbas_walk allocates;
# exit 33 means the walk zeroed that mark and found the free, 4 means the mark stayed queued, 1 means
# the arena handed back clean memory, 5 means the name lookup missed step1.
_WALK_DRIVER = (
    "fn wm_byte(buf: i64, i: i64) -> i64 {\n    return __mind_load_i64(buf + i) & 255;\n}\nfn wm_eq(buf: i64, a: i64, b: i64, n: i64) -> i64 {\n"
    "    let mut k: i64 = 0;\n    while k < n {\n        if wm_byte(buf, a + k) != wm_byte(buf, b + k) {\n            return 0;\n        }\n"
    "        k = k + 1;\n    }\n    return 1;\n}\nfn nb_last_def_idx(buf: i64, fns: i64, n_fns: i64, lo: i64, hi: i64) -> i64 {\n    let mut k: i64 = 0;\n"
    "    let mut found: i64 = 0 - 1;\n    while k < n_fns {\n        let name: i64 = ast_child0(__mind_load_i64(fns + k * 8));\n"
    "        let nlo: i64 = ast_span_lo(name);\n        let nhi: i64 = ast_span_hi(name);\n        if nhi - nlo == hi - lo {\n"
    "            if wm_eq(buf, nlo, lo, hi - lo) == 1 {\n                found = k;\n            }\n        }\n        k = k + 1;\n    }\n"
    "    return found;\n}\nfn wm_node(k: i64, c0: i64, c1: i64, c2: i64, aux: i64, lo: i64, hi: i64) -> i64 {\n    let n: i64 = __mind_alloc(64);\n"
    "    __mind_store_i64(n + 0, k);\n    __mind_store_i64(n + 8, lo);\n    __mind_store_i64(n + 16, hi);\n    __mind_store_i64(n + 24, c0);\n"
    "    __mind_store_i64(n + 32, c1);\n    __mind_store_i64(n + 40, c2);\n    __mind_store_i64(n + 48, aux);\n    __mind_store_i64(n + 56, 0);\n"
    "    return n;\n}\nfn wm_fill(addr: i64, n: i64, v: i64) -> i64 {\n    let mut i: i64 = 0;\n    while i < n {\n"
    "        __mind_store_i64(addr + i * 8, v);\n        i = i + 1;\n    }\n    return 0;\n}\nfn main() -> i64 {\n    let b: i64 = __mind_alloc(32);\n"
    "    __mind_store_i64(b + 0, 1852399981);\n    __mind_store_i64(b + 8, 212339094643);\n    __mind_store_i64(b + 16, 7376725140034117471);\n"
    "    __mind_store_i64(b + 24, 6645106);\n    let cond: i64 = wm_node(ast_int_lit(), 0, 0, 0, 0, 0, 0);\n"
    "    let step_id: i64 = wm_node(ast_ident(), 0, 0, 0, 0, 8, 13);\n    let call_step: i64 = wm_node(ast_call(), step_id, 0, 0, 0, 0, 0);\n"
    "    let one_step: i64 = __mind_alloc(8);\n    __mind_store_i64(one_step, call_step);\n"
    "    let wbody: i64 = wm_node(ast_block(), one_step, 0, 0, 1, 0, 0);\n    let wh: i64 = wm_node(ast_while(), cond, wbody, 0, 0, 0, 0);\n"
    "    let one_wh: i64 = __mind_alloc(8);\n    __mind_store_i64(one_wh, wh);\n    let main_body: i64 = wm_node(ast_block(), one_wh, 0, 0, 1, 0, 0);\n"
    "    let main_id: i64 = wm_node(ast_ident(), 0, 0, 0, 0, 0, 4);\n    let main_fn: i64 = wm_node(ast_fn_def(), main_id, 0, main_body, 0, 0, 0);\n"
    "    let free_id: i64 = wm_node(ast_ident(), 0, 0, 0, 0, 16, 27);\n    let call_free: i64 = wm_node(ast_call(), free_id, 0, 0, 0, 0, 0);\n"
    "    let ret: i64 = wm_node(ast_return(), call_free, 0, 0, 0, 0, 0);\n    let one_ret: i64 = __mind_alloc(8);\n    __mind_store_i64(one_ret, ret);\n"
    "    let step_body: i64 = wm_node(ast_block(), one_ret, 0, 0, 1, 0, 0);\n    let step_id2: i64 = wm_node(ast_ident(), 0, 0, 0, 0, 8, 13);\n"
    "    let step_fn: i64 = wm_node(ast_fn_def(), step_id2, 0, step_body, 0, 0, 0);\n    let ordered: i64 = __mind_alloc(16);\n"
    "    __mind_store_i64(ordered, main_fn);\n    __mind_store_i64(ordered + 8, step_fn);\n    let idx: i64 = nb_last_def_idx(b, ordered, 2, 8, 13);\n"
    "    if idx != 1 {\n        return 5;\n    }\n    let pad: i64 = __mind_alloc(8);\n    let filled: i64 = wm_fill(pad + 8, 200, 1);\n"
    "    let probe: i64 = __mind_alloc(8);\n    if __mind_load_i64(probe) != 1 {\n        return 1;\n    }\n    let got: i64 = nbas_walk(b, ordered, 2);\n"
    "    if got != 1 {\n        return 4;\n    }\n    return 33 + filled;\n}\n"
)


def _walk_mark_source(src_dir: pathlib.Path) -> bytes:
    ast = (src_dir / "nb_ast.mind").read_text()
    sel = (src_dir / "nb_alloc_select.mind").read_text()
    depth = (src_dir / "nb_alloc_depth.mind").read_text()
    return (_extract_fns(ast, _WALK_AST) + _extract_fns(depth, _WALK_DEPTH) + _extract_fns(sel, _WALK_SEL) + _WALK_DRIVER).encode()


_CELL_ZERO_DRIVER = """
fn cz_dirty(addr: i64, n: i64) -> i64 {
    let mut k: i64 = 0;
    while k < n {
        __mind_store_i64(addr + k * 8, 90);
        k = k + 1;
    }
    return 0;
}
fn main() -> i64 {
    let a: i64 = __mind_alloc(8);
    let d1: i64 = cz_dirty(a + 8, 24);
    let raw: i64 = __mind_alloc(144);
    if __mind_load_i64(raw + 136) != 90 {
        return 1;
    }
    let d2: i64 = cz_dirty(raw + 144, 24);
    let c: i64 = nbwm_cell();
    if c < raw + 144 {
        return 2;
    }
    if c > raw + 160 {
        return 2;
    }
    if __mind_load_i64(c + 136) != 0 {
        return 3;
    }
    if __mind_load_i64(c + 128) != 0 {
        return 4;
    }
    return 33;
}
"""
# A store through an allocated pointer. The free is the value of the store, so only the
# dereference-assignment arm of the walk sees it. 1,100 x 1 MB.
_DEREF_ASSIGN_ROW = (
    b'fn main() -> i64 {\n    let cell: i64 = __mind_alloc(8);\n    let mut i: i64 = 0;\n'
    b'    let mut acc: i64 = 0;\n    while i < 1100 {\n        let p: i64 = __mind_alloc(1000000);\n'
    b'        __mind_store_i64(p, i);\n        acc = acc + __mind_load_i64(p) - i;\n        *cell = __mind_free(p);\n'
    b'        i = i + 1;\n    }\n    return acc + 33;\n'
    b'}\n'
)
_DEREF_ASSIGN_CALLEE_ROW = (
    b'fn main() -> i64 {\n    let cell: i64 = __mind_alloc(8);\n    let mut i: i64 = 0;\n'
    b'    let mut acc: i64 = 0;\n    while i < 1100 {\n        let p: i64 = __mind_alloc(1000000);\n'
    b'        __mind_store_i64(p, i);\n        acc = acc + __mind_load_i64(p) - i;\n        let z: i64 = step(cell, p);\n'
    b'        i = i + 1;\n    }\n    return acc + 33;\n'
    b'}\nfn step(cell: i64, p: i64) -> i64 {\n    *cell = __mind_free(p);\n'
    b'    return 0;\n}\n'
)
# A free that is the value of a store through a reference, in a while loop (1,100 x 1 MB). The native
# lowering refuses the prefix `&` (row licm_addr of native_lane_value_shapes_smoke.py): no image. When
# the program compiles, this REFUSED row turns red and must become a RECLAIM row (exit status 33).
_REF_STORE_ROW = (
    b'fn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut x: i64 = 5;\n    let r: i64 = &x;\n'
    b'    while i < 1100 {\n        let p: i64 = __mind_alloc(1000000);\n        *r = __mind_free(p);\n'
    b'        i = i + 1;\n    }\n    return x + 33;\n}\n'
)
_BIG_FREE = (
    "    let mut i: i64 = 0;\n    let mut acc: i64 = 0;\n    while i < 1100 {\n"
    "        let p: i64 = __mind_alloc(1000000);\n        __mind_store_i64(p, i);\n"
    "        acc = acc + __mind_load_i64(p) - i;\n        let z: i64 = __mind_free(p);\n        i = i + 1;\n    }\n"
    "    return acc + 33;\n}\n"
)
_IDLE_FREE = (
    "    let mut q: i64 = 0;\n    while q != 0 {\n        let nx: i64 = __mind_load_i64(q);\n"
    "        let z: i64 = __mind_free(q);\n        q = nx;\n    }\n    return sink + 33;\n}\n"
)


def _zeros(n: int) -> str:
    return ", ".join(["0"] * n)


def _exhaust_array() -> bytes:
    return (
        "fn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut sink: i64 = 0;\n    while i < 40000 {\n"
        f"        let a: [i64; 4096] = [{_zeros(4096)}];\n        sink = sink + a[0];\n        i = i + 1;\n    }}\n" + _IDLE_FREE
    ).encode()


def _exhaust_field() -> bytes:
    return (
        "struct R {\n    xs: [i64; 4096],\n}\nfn main() -> i64 {\n"
        f"    let r: R = R {{ xs: [{_zeros(4096)}] }};\n"
        "    let mut i: i64 = 0;\n    let mut sink: i64 = 0;\n    while i < 40000 {\n"
        "        let a: [i64; 4096] = r.xs;\n        sink = sink + a[0];\n        i = i + 1;\n    }\n" + _IDLE_FREE
    ).encode()


def _exhaust_struct() -> bytes:
    fields = ", ".join(f"f{i}: i64" for i in range(16))
    inits = ", ".join(f"f{i}: 0" for i in range(16))
    idle = _IDLE_FREE.replace("sink", "acc")
    return (
        f"struct S {{ {fields} }}\nfn main() -> i64 {{\n    let mut i: i64 = 0;\n    let mut acc: i64 = 0;\n"
        "    while i < 10000000 {\n"
        f"        let s: S = S {{ {inits} }};\n        acc = acc + s.f0;\n        i = i + 1;\n    }}\n" + idle
    ).encode()


def generated_row(name: str, src_dir: pathlib.Path) -> bytes:
    """Bytes of a default-profile row that has no fixture file. `src_dir` is the compiler source
    the row extracts (the mutant copy, when one is planted)."""
    if name == "cell_zero":
        return (_extract_fns((src_dir / "nb_branch_memo.mind").read_text(), ("nbwm_cell",)) + _CELL_ZERO_DRIVER).encode()
    if name == "arm_deref_assign":
        return _DEREF_ASSIGN_ROW
    if name == "arm_deref_assign_callee":
        return _DEREF_ASSIGN_CALLEE_ROW
    if name == "ref_store_free":
        return _REF_STORE_ROW
    if name == "realloc_blocked":
        return (
            "fn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut acc: i64 = 0;\n    while i < 1100 {\n"
            "        let p: i64 = __mind_alloc(1000000);\n        __mind_store_i64(p, i);\n"
            "        let live: i64 = __mind_alloc(16);\n        __mind_store_i64(live, 1);\n"
            "        let q: i64 = __mind_realloc(p, 1004096);\n        acc = acc + __mind_load_i64(q) - i;\n"
            "        let z1: i64 = __mind_free(q);\n        let z2: i64 = __mind_free(live);\n        i = i + 1;\n"
            "    }\n    return acc + 33;\n}\n"
        ).encode()
    if name == "ctl_bumpy":
        return ("// mind: native_alloc = bumpy\nfn main() -> i64 {\n" + _BIG_FREE).encode()
    if name == "ctl_bumx":
        return ("// mind: native_alloc = bumx\nfn main() -> i64 {\n" + _BIG_FREE).encode()
    if name == "ctl_after_code":
        return (
            "fn helper() -> i64 {\n    return 1;\n}\n// mind: native_alloc = bump\nfn main() -> i64 {\n"
            "    let mut i: i64 = 0;\n    let mut acc: i64 = 0;\n    let h: i64 = helper();\n    while i < 1100 {\n"
            "        let p: i64 = __mind_alloc(1000000);\n        __mind_store_i64(p, i);\n"
            "        acc = acc + __mind_load_i64(p) - i;\n        let z: i64 = __mind_free(p);\n        i = i + 1;\n"
            "    }\n    return acc + h + 32;\n}\n"
        ).encode()
    if name == "ctl_crlf":
        return (
            "// mind: native_alloc = bump\r\nfn main() -> i64 {\n    let mut i: i64 = 0;\n    let mut acc: i64 = 0;\n"
            "    while i < 100 {\n        let p: i64 = __mind_alloc(1000);\n        __mind_store_i64(p, i);\n"
            "        acc = acc + __mind_load_i64(p) - i;\n        let z: i64 = __mind_free(p);\n        i = i + 1;\n"
            "    }\n    return acc + 33;\n}\n"
        ).encode()
    if name == "mutrec_nofree":
        return (
            "fn f(n: i64) -> i64 {\n    if n == 0 {\n        return 0;\n    }\n    return g(n);\n}\n"
            "fn g(n: i64) -> i64 {\n    return f(n - 1) + 1;\n}\nfn main() -> i64 {\n"
            "    let mut i: i64 = 0;\n    let mut a: i64 = 0;\n    while i < 3 {\n        a = a + f(4);\n        i = i + 1;\n"
            "    }\n    return a + 21;\n}\n"
        ).encode()
    if name == "exhaust_array":
        return _exhaust_array()
    if name == "exhaust_field":
        return _exhaust_field()
    if name == "exhaust_struct":
        return _exhaust_struct()
    if name == "walk_mark":
        return _walk_mark_source(src_dir)
    if name in ("bump_overshoot", "bump_exact_fill"):
        # the 1 GiB arena less the 16-byte block header; one byte more does not fit
        size = (1 << 30) - 16 + (name == "bump_overshoot")
        more = "    let q: i64 = __mind_alloc(8);\n    if q == 0 {\n        return 2;\n    }\n" if name == "bump_exact_fill" else ""
        # the directive keeps the stop of a user site (bit 5 of the flags word is off)
        return (f"// mind: native_alloc = bump\nfn main() -> i64 {{\n    let p: i64 = __mind_alloc({size});\n{more}"
                "    if p == 0 {\n        return 1;\n    }\n    return 33;\n}\n").encode()
    if name in RET0_ROWS:
        return _ret0_row(name)
    if name in OPTIN_ROWS:
        return optin_source(name, _ret0_row, src_dir)
    if name in LITERAL_USER_ROWS:
        # the ret0 line and a user allocation call set bit 5 of the flags word; the literal sites still stop (exit 70)
        return RET0_LINE.encode() + generated_row(name[:-2], src_dir).replace(b"fn main() -> i64 {\n", b"fn main() -> i64 {\n    let u: i64 = __mind_alloc(8);\n", 1)
    raise KeyError(name)


# --- a request that does not fit returns 0 at an allocation call in USER code (main.mind nb_alloc_ret0_flag) of a source
# with the line `// mind: native_alloc = ret0`; a library body keeps its stop. name -> (class, exit status) ---
RET0_ROWS = {
    "ret0_big": ("BUMP", 3), "ret0_eleven": ("BUMP", 20), "ret0_realloc": ("BUMP", 3),
    "ret0_cursor": ("BUMP", 3), "ret0_ends": ("BUMP", 3), "ret0_lib": ("BUMP", 70),
    "ret0_big_r": ("RECLAIM", 3), "ret0_eleven_r": ("RECLAIM", 20), "ret0_realloc_r": ("RECLAIM", 3),
    "ret0_cursor_r": ("RECLAIM", 3), "ret0_lib_r": ("RECLAIM", 70),
    "ret0_reonly": ("BUMP", 3), "ret0_thenlib_r": ("RECLAIM", 70),
    # the failed call is in a TAIL std module (ring, sha256), far above the first seed module: the user-offset test of
    # the guard (nbas_user_site) is checked at a library body that sits near the end of the std blob
    "ret0_ringlib": ("BUMP", 70), "ret0_ringlib_r": ("RECLAIM", 70),
    "ret0_shalib": ("BUMP", 70), "ret0_shalib_r": ("RECLAIM", 70),
}
_RET0_BODY = {
    # one block of 1.1e9 does not fit the 1 GiB arena
    "big": "    let p: i64 = __mind_alloc(1100000000);\n    if p == 0 {\n        return 3;\n    }\n    return 1;\n",
    # the 11th block of 100 MB returns 0: exit 10 + 10
    "eleven": ("    let mut i: i64 = 0;\n    let mut bad: i64 = 0;\n    while i < 11 {\n        let p: i64 = __mind_alloc(100000000);\n"
               "        if p == 0 {\n            if bad == 0 {\n                bad = 10 + i;\n            }\n        }\n"
               "        if p != 0 {\n            __mind_store_i64(p + 99999992, i);\n        }\n        i = i + 1;\n    }\n    return bad;\n"),
    # a growth that does not fit returns 0 before the copy: the old block still reads 41
    "realloc": ("    let p: i64 = __mind_alloc(600000000);\n    __mind_store_i64(p, 41);\n    let q: i64 = __mind_realloc(p, 1200000000);\n"
                "    if q == 0 {\n        return __mind_load_i64(p) - 38;\n    }\n    return 1;\n"),
    # a failed request moves nothing: the next block is where it would have been, a later large block does not overlap it
    "cursor": ("    let a: i64 = __mind_alloc(32);\n    if __mind_alloc(2000000000) != 0 {\n        return 11;\n    }\n"
               "    let b: i64 = __mind_alloc(32);\n    if b != a + 40 {\n        return 12;\n    }\n    __mind_store_i64(b, 77);\n"
               "    let big: i64 = __mind_alloc(900000000);\n    if big < b + 40 {\n        return 13;\n    }\n"
               "    __mind_store_i64(big + 899999992, 2);\n    return __mind_load_i64(b) - 74;\n"),
    # the boundary pair (the largest block fits, 8 bytes more do not), then a full arena gives 0, not a fault
    "ends": ("    if __mind_alloc(1073741816) != 0 {\n        return 11;\n    }\n    let q: i64 = __mind_alloc(1073741808);\n"
             "    if q == 0 {\n        return 12;\n    }\n    __mind_store_i64(q + 1073741800, 5);\n"
             "    if __mind_alloc(8) != 0 {\n        return 13;\n    }\n    return __mind_load_i64(q + 1073741800) - 2;\n"),
    # the failed call is in a library body (std arena_new tests for 0): it keeps its stop; the user call sets bit 5
    "lib": "    let u: i64 = __mind_alloc(16);\n    let a: i64 = arena_new(1100000000 + u - u);\n    if a == 0 {\n        return 4;\n    }\n    return 1;\n",
    # std ring_new(1 GiB) allocates the whole backing block and tests for 0; the user call sets bit 5
    "ringlib": "    let u: i64 = __mind_alloc(16);\n    let r: i64 = ring_new(1073741824 + u - u);\n    if r == 0 {\n        return 4;\n    }\n    return 1;\n",
    # a block fills the arena up to less than the 704-byte work block of std sha256_checked (it returns -2 on a failed allocation and
    # keeps its stop); the fill size differs per class (measured: at the BUMP size the RECLAIM image still has room for the work block)
    "shalib": ("    let out: i64 = __mind_alloc(32);\n    let fill: i64 = __mind_alloc(@FILL@);\n"
               "    let rc: i64 = sha256_checked(out, 0, out);\n    if rc == 0 - 2 {\n        return 4;\n    }\n    return fill - fill + 1;\n"),
    # the only allocation call of the image is a realloc: it alone selects the return-0 form
    "reonly": "    let q: i64 = __mind_realloc(0, 1100000000);\n    if q == 0 {\n        return 3;\n    }\n    return 1;\n",
    # a user call that returned 0 leaves the unwind word set: the library entry clears it and still stops
    "thenlib": ("    let u: i64 = __mind_alloc(1100000000);\n    if u != 0 {\n        return 1;\n    }\n"
                "    let a: i64 = arena_new(1100000000 + u);\n    if a == 0 {\n        return 4;\n    }\n    return 2;\n"),
}

# the twins of the ret0 rows without the line (the 0.10.4 result) and the control rows of the line
OPTIN_ROWS = optin_rows(RET0_ROWS)


# the three literal-exhaust rows with a user allocation call in main: a literal site never takes the return-0 form
LITERAL_USER_ROWS = ("exhaust_struct_u", "exhaust_array_u", "exhaust_field_u")


def _ret0_row(name: str, line: bool = True) -> bytes:
    key = name.split("_")[1]
    head = {"lib": "arena", "thenlib": "arena", "ringlib": "ring", "shalib": "sha256"}.get(key)
    head = f"import std.{head};\n\n" if head else ""
    reclaim = name.endswith("_r")  # a free at a loop position selects RECLAIM
    body = ("    let d: i64 = drop_loop(0);\n" if reclaim else "") + _RET0_BODY[key].replace("@FILL@", "1073737304" if reclaim else "1073741168")
    tail = ("\nfn drop_loop(x: i64) -> i64 {\n    let mut i: i64 = 0;\n    while i < x {\n        let z: i64 = __mind_free(0);\n"
            "        i = i + 1;\n    }\n    return 0;\n}\n") if reclaim else ""
    return ((RET0_LINE if line else "") + head + "fn main() -> i64 {\n" + body + "}\n" + tail).encode()


def user_alloc(src: bytes) -> bool:
    """The image of `src` holds an allocation call in user code, the ret0 line and no bump line (flags bit 5):
    it carries the return-0 blob, and its BUMP image differs from the base compiler's by design."""
    lead = []
    for line in src.split(b"\n"):  # the directive counts in the leading `//` block only (nbas_directive)
        if not line.startswith(b"//"):
            break
        lead.append(line.rstrip(b"\r"))
    code = re.sub(rb"//[^\n]*", b"", src)
    return (re.search(rb"\b__mind_(re)?alloc\b", code) is not None and RET0_LINE.strip().encode() in lead
            and BUMP_LINE.strip().encode() not in lead)


# --- planted changes of the allocator-class smoke (self_host_native_alloc_bounded_smoke.py --mutant) ---
# name -> (file, old text, new text): one planted change of the compiler sources. Each must turn a row red.
# MUTANT_ROWS: the rows that each planted change must turn red. A red verdict of any other row does not kill the
# mutant: a row that fails for its own reason must not hide a mutant that survives.
_USER_ROWS = set(RET0_ROWS) - {"ret0_lib", "ret0_lib_r", "ret0_thenlib_r", "ret0_ringlib", "ret0_ringlib_r", "ret0_shalib", "ret0_shalib_r"}
_ROW_MACRO = {"@user@": sorted(_USER_ROWS), "@nol_user@": sorted(NOLINE + n for n in _USER_ROWS)}
_M = _tsv("native_alloc_mutants.tsv")
MUTANTS = {n: (f, old, new) for n, f, old, new, _, _ in _M}
MUTANT_ROWS = {n: {x for r in rows.split(",") for x in _ROW_MACRO.get(r, [r])} for n, _, _, _, rows, _ in _M}


# --- the parts record of the compiler (a check of the allocator-class smoke) ---
_PARTS_SITES = ("main.mind", "native_emission_context.mind", "native_scoped_source_image.mind")


def parts_record_fits() -> bool:
    """The route and both development drivers allocate 8 bytes past the largest offset that any
    compiler module reads or writes through `parts + K` / `finished + K` (comments do not count)."""
    code = {p.name: re.sub(r"//[^\n]*", "", p.read_text()) for p in _DATA.parent.glob("*.mind")}
    need = 8 + max(int(k) for t in code.values() for k in re.findall(r"\b(?:parts|finished) \+ (\d+)\b", t))
    return all(re.findall(r"\blet parts: i64 = __mind_alloc\((\d+)\);", code[n]) == [str(need)] for n in _PARTS_SITES)


# --- the native_opt Full note rule of the identity tool ---
FULL_LINE = b"// mind: native_opt = full"


def is_full_source(text: str) -> bool:
    """The compiler reads Full from line 1 only: the 26 bytes, then a newline, a carriage return or the end."""
    return text.startswith(FULL_LINE.decode()) and text[len(FULL_LINE):len(FULL_LINE) + 1] in ("", "\n", "\r")


def full_note_why(data: bytes, note, twin) -> str:
    """'' when `note` (n_type, desc) of a Full image is SHA-256 over its base note and the 26 directive bytes.
    The base of a type 2 note is SHA-256 of the compiled buffer `data` (std prefix + source); the base of a
    type 1 note is the type 1 note `twin` of the Off image of the same source without line 1."""
    if note is None:
        return "no note"
    if note[0] == 2:
        base = hashlib.sha256(data).digest()
    elif note[0] == 1 and twin and twin[0] == 1:
        base = twin[1]
    else:
        return f"note type {note[0]}, Off twin note {twin and twin[0]}"
    want = hashlib.sha256(base + FULL_LINE).digest()
    return "" if note[1] == want else f"type {note[0]} note {note[1].hex()[:16]}, the Full form is {want.hex()[:16]}"


def full_note_facts(source: dict, pairs: list, std: bytes, compile_cand, jobs: int) -> tuple[dict, collections.Counter]:
    """name -> '' or why, for each Full program with a candidate image, and the note types it saw."""
    is_image = lambda r: r[0] == 0 and r[1][:4] == b"\x7fELF"
    full = [(n, c[1]) for n, _r, c in pairs if is_full_source(source.get(n, "")) and is_image(c)]
    notes = {n: note_desc(img) for n, img in full}
    twin_src = [(n, source[n].split("\n", 1)[1] if "\n" in source[n] else "") for n, _ in full if (notes[n] or (0,))[0] == 1]
    with ThreadPoolExecutor(jobs) as pool:
        twins = {n: note_desc(t[1]) if is_image(t) else None for (n, _), t in zip(twin_src, pool.map(lambda p: compile_cand(p[1]), twin_src))}
    whys = {n: full_note_why(std + source[n].encode(), notes[n], twins.get(n)) for n, _ in full}
    return whys, collections.Counter((notes[n] or (0,))[0] for n, _ in full)


def full_note_selftest() -> bool:
    """The rule takes the Full form of both note types and refuses the planted breaks: no wrap (type 1 and 2),
    a 25-byte directive, a wrong type. (A wrapped Off note is the Off identity's to catch.)"""
    data, x = b"std+source", hashlib.sha256(b"twin").digest()
    wrap = lambda base, r=FULL_LINE: hashlib.sha256(base + r).digest()
    good = [((2, wrap(hashlib.sha256(data).digest())), None), ((1, wrap(x)), (1, x))]
    bad = [((2, hashlib.sha256(data).digest()), None), ((1, x), (1, x)), ((1, wrap(x, FULL_LINE[:25])), (1, x)),
           ((1, wrap(x)), (2, x)), ((3, wrap(x)), (1, x)), (None, (1, x))]
    lines = is_full_source("// mind: native_opt = full\nfn") and is_full_source("// mind: native_opt = full")
    near = not any(is_full_source(t) for t in ("// mind: native_opt = full2\n", " // mind: native_opt = full\n", "fn main() {}\n"))
    return lines and near and all(full_note_why(data, n, t) == "" for n, t in good) and all(full_note_why(data, n, t) for n, t in bad)


def _note_elf(note: bytes, mark: int) -> bytes:
    """Synthetic ELF whose only program header is a PT_NOTE. `mark` differs the image, not the note."""
    blob = bytearray(0x80 + len(note))
    blob[:4] = b"\x7fELF"
    struct.pack_into("<Q", blob, 0x20, 0x40)
    struct.pack_into("<H", blob, 0x38, 1)
    struct.pack_into("<IIQQQQ", blob, 0x40, 4, 4, 0x78, 0, 0, len(note))
    blob[0x78:0x78 + len(note)] = note
    blob[-1] = mark
    return bytes(blob)


# --- the native_opt speed gates (moved out of _selfhost_identity.py): instructions:u exact, cycles:u release ---
SPEED_LOOPS = "examples/mindc_mind/testdata/native_lsra/SPEED.txt"
SPEED_FLOOR = "examples/mindc_mind/testdata/native_lsra/SPEED_FLOOR.txt"
_DIRECTIVE = "// mind: native_opt = full\n"
# The quiet-core protocol of the baseline measurement: before each run the measured CPU and its SMT siblings are idle
# >= 99 percent over 2 s (checks 5 s apart for 10 minutes; else the run is void, a red row), and one image is accepted
# only with a cycles spread (max - min) / median at or below 1.0 percent (a repetition above it is void and is measured
# again, SPREAD_TRIES repetitions at most; the last one is judged).
QUIET_IDLE, QUIET_TRIES, QUIET_WAIT, SPREAD_MAX, SPREAD_TRIES = 99.0, 120, 5, 0.01, 3
# Off compile cost: the compiler under test and the committed seed of its memory layout compile the compiler source of
# this tree at Off; instructions:u of the compiler / the seed must stay at or below this ratio (no Off analysis cost).
SELF_COMPILE_MAX = 1.01


def _perf_count(image: bytes, events: str = "instructions:u") -> tuple | None:
    """(exit status, stdout, one count per event) of one image under perf stat; None when an event did not count
    over 100.00 percent of the run (no perf program, no counter, multiplexed) or the run timed out."""
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "a"
        p.write_bytes(image)
        p.chmod(0o755)
        try:
            r = subprocess.run(["perf", "stat", "-x,", "-e", events, str(p)], stdin=subprocess.DEVNULL,
                               capture_output=True, timeout=120)
        except (subprocess.TimeoutExpired, OSError):
            return None
    got = {f[2].decode(): int(f[0]) for f in (ln.split(b",") for ln in r.stderr.splitlines())
           if len(f) > 4 and f[0].isdigit() and f[4].startswith(b"100.00")}
    want = events.split(",")
    return (r.returncode, r.stdout, *(got[e] for e in want)) if all(e in got for e in want) else None


def _image(compiler: str, std: bytes, text: str) -> bytes | None:
    data = std + text.encode()
    r = start_child([compiler], struct.pack("<qq", len(std), len(data)) + data, capture_output=True, timeout=600)
    return r.stdout if r.returncode == 0 and r.stdout[:4] == b"\x7fELF" else None


def _geomean(xs: list) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def speed_verdict(rows: list) -> tuple[list[str], list, float]:
    """rows: (name, off, full) with off/full a _perf_count tuple. off None: the program is outside the lane (no row).
    full a str with an off count: the Full build was refused or did not count, a RED row (never dropped)."""
    bad = [f"{n}: {g}" for n, b, g in rows if b and isinstance(g, str)]
    pairs = [(n, b, g) for n, b, g in rows if b and not isinstance(g, str)]
    bad += [f"{n}: Off exit {b[0]}, Full exit {g[0]} (or stdout differs)" for n, b, g in pairs if b[:2] != g[:2]]
    big = [(n, b[2] / g[2]) for n, b, g in pairs if b[:2] == g[:2] and b[2] >= 1_000_000 and g[2] > 0]
    bad += [f"{n}: Off/Full instructions:u {r:.3f} < 0.990" for n, r in big if r < 0.99]
    geo = _geomean([r for _, r in big])
    if len(big) < 3:
        bad.append(f"void: {len(big)} programs of >= 1M instructions measured, 3 needed")
    elif geo < 1.0:
        bad.append(f"geomean Off/Full {geo:.3f} < 1.000")
    return bad, big, geo


def cycles_verdict(rows: list, floor: float, committed: float) -> tuple[list[str], list, float]:
    """rows: (name, off, full): cycles of the Off and the Full runs, or full a str (why there are none: red).
    spread of a loop = the larger (max - min) / median of its two images. Red: a loop whose Full median is above
    the Off median times (1 + spread); a loop whose spread is above SPREAD_MAX (a noisy core: void); a geomean of
    median Off / median Full below floor; floor below committed."""
    bad, ratios = [f"{n}: {full}" for n, _, full in rows if isinstance(full, str)], []
    for n, off, full in (r for r in rows if not isinstance(r[2], str)):
        mo, mf = statistics.median(off), statistics.median(full)
        spread = max((max(s) - min(s)) / statistics.median(s) for s in (off, full))
        ratios.append((n, mo / mf, spread))
        if spread > SPREAD_MAX:
            bad.append(f"{n}: cycles spread {spread:.4f} is above {SPREAD_MAX:.4f} (a noisy core: the run is void)")
        if mf > mo * (1 + min(spread, SPREAD_MAX)):
            bad.append(f"{n}: Full median {mf:.0f} cycles:u is slower than Off {mo:.0f} beyond the spread {spread:.4f}")
    geo = _geomean([r for _, r, _ in ratios])
    if len(ratios) < 3:
        bad.append(f"void: {len(ratios)} loops measured, 3 needed")
    elif geo < floor:
        bad.append(f"geomean Off/Full cycles:u {geo:.3f} < floor {floor:.3f}")
    if floor < committed:
        bad.append(f"floor {floor:.3f} is below the committed floor {committed:.3f} (ratchet: a floor only rises)")
    return bad, ratios, geo


def memory_ranges(elf: bytes) -> list[tuple[int, int]]:
    """(address, size) of the heap and the stack of a native image. The start code reserves them; the header that marks the
    stack names them (p_paddr = the end of the heap, p_vaddr and p_memsz = the stack). An image from before that has them as
    its writable load segments."""
    phoff, n = struct.unpack_from("<Q", elf, 32)[0], struct.unpack_from("<H", elf, 56)[0]
    heads = [struct.unpack_from("<IIQQQQQQ", elf, phoff + 56 * i) for i in range(n)]
    for h in heads:
        if h[0] == 0x6474E551 and h[6]:
            return [(0x100_0000, h[4] - 0x100_0000), (h[3], h[6])]
    return [(h[3], h[6]) for h in heads if h[0] == 1 and h[1] & 2]


def _layout(elf: bytes) -> tuple:
    """The memory layout of a compiler."""
    return tuple(memory_ranges(elf))


def self_compile_verdict(seed: tuple | None, cand: tuple | None) -> list[str]:
    """seed/cand: (stdout, instructions:u) of one Off self-compile, or None. Red: a cost above the limit, or another image."""
    if seed is None or cand is None:
        return [f"self_compile: the {'seed' if seed is None else 'compiler'} gave no image or no instructions:u count"]
    if cand[1] * 100 > seed[1] * round(SELF_COMPILE_MAX * 100):
        return [f"self_compile: Off cost {cand[1] / seed[1]:.5f} x the seed is above {SELF_COMPILE_MAX:.2f}"]
    return [] if cand[0] == seed[0] else ["self_compile: the Off image of the compiler source differs from the seed image"]


def self_compile_row(compiler: str) -> tuple[list[str], str]:
    """The Off self-compile cost row: the compiler under test and the committed default seed each compile the compiler
    source of this tree (stage1 form, self mode) once under perf; self_compile_verdict on the counts. Both have the default
    layout: a compiler of another one (a minted stage2) builds itself in the default layout first and that image is measured,
    because the other committed seed has the user's 384 MiB of stack, which does not hold this source."""
    seed, image = _REPO / FROZEN_SEED, capture_bundle(_REPO, COMPILER_COMPONENTS).stdin_image
    if _layout(pathlib.Path(compiler).read_bytes()) != _layout(seed.read_bytes()):
        built = start_child([compiler], self_mode_image(image, pathlib.Path(compiler)), capture_output=True, timeout=1800)
        if built.returncode != 0 or built.stdout[:4] != b"\x7fELF":
            return [f"self_compile: the compiler does not build itself: rc={built.returncode} {built.stderr[-160:]!r}"], "none"
        with tempfile.TemporaryDirectory() as td:
            own = pathlib.Path(td) / "default.elf"
            own.write_bytes(built.stdout)
            own.chmod(0o755)
            return self_compile_row(str(own)) if _layout(built.stdout) == _layout(seed.read_bytes()) else (
                ["self_compile: the compiler does not emit the memory layout of the committed seed"], "none")

    def count(elf: pathlib.Path) -> tuple | None:
        r = start_child(["perf", "stat", "-x,", "-e", "instructions:u", str(elf)], self_mode_image(image, elf),
                        capture_output=True, timeout=1800)
        got = [int(f[0]) for f in (ln.split(b",") for ln in r.stderr.splitlines())
               if len(f) > 4 and f[0].isdigit() and f[2] == b"instructions:u" and f[4].startswith(b"100.00")]
        return (r.stdout, got[0]) if r.returncode == 0 and r.stdout[:4] == b"\x7fELF" and got else None

    ref, cand = count(seed), count(pathlib.Path(compiler))
    same = "equal" if ref and cand and ref[0] == cand[0] else "differ"
    return self_compile_verdict(ref, cand), f"{cand[1] / ref[1]:.5f} seed={seed.parent.name} outputs {same}" if ref and cand else "none"


def _speed_controls() -> list[str]:
    """Planted rows each verdict must refuse, and clean sets it must pass; [] when every control holds."""
    ok, off, fast = (0, b"", 2_000_000), [120.0, 120.5] * 5, [100.0, 100.5] * 5
    noisy, seed = [100.0, 100.5] * 4 + [100.0, 102.0], (b"\x7fELF", 1_000_000)
    checks = ((speed_verdict([("a", ok, ok)] * 3)[0] == [], "a clean instructions set is red"),
              (speed_verdict([("a", ok, ok)] * 3 + [("r", ok, "FULL REFUSED")])[0] != [], "a refused Full row is not red"),
              (cycles_verdict([("a", off, fast)] * 3, 1.1, 1.1)[0] == [], "a clean cycles set is red"),
              (cycles_verdict([("a", off, fast)] * 3 + [("s", fast, off)], 1.0, 1.0)[0] != [], "a slow Full is not red"),
              (cycles_verdict([("a", off, fast)] * 3, 1.0, 1.1)[0] != [], "a lowered floor is not red"),
              (cycles_verdict([("a", off, fast)] * 3 + [("r", off, "FULL REFUSED")], 1.0, 1.0)[0] != [],
               "a refused Full loop is not red"),
              (cycles_verdict([("a", off, fast)] * 3 + [("n", off, noisy)], 1.0, 1.0)[0] != [], "a noisy loop is not red"),
              (quiet_why({1: 99.5, 37: 99.9}) is None, "a quiet core and sibling is void"),
              (quiet_why({1: 99.5, 37: 40.0}) is not None, "a busy sibling is not void"),
              (self_compile_verdict(seed, (b"\x7fELF", 1_010_000)) == [], "an Off cost of 1.010 is red"),
              (self_compile_verdict(seed, (b"\x7fELF", 1_010_001)) != [], "an Off cost above 1.010 is not red"),
              (self_compile_verdict(seed, None) != [], "a failed self-compile is not red"),
              (self_compile_verdict(seed, (b"\x7fELF\x01", 1_000_000)) != [], "a self-compile image that differs is not red"))
    return [why for held, why in checks if not held]


def _report(bad: list, controls: list) -> None:
    print("  " + ("FAIL  speed controls: " + "; ".join(controls) if controls else "PASS  speed controls: 13 planted cases"))
    for b in bad:
        print("  FAIL  " + b)


def speed_ratio(compiler: str, programs: list, jobs: int = 6) -> int:
    """The instructions:u gate: one compiler builds each program Off and Full (the directive line); perf counts
    instructions:u of both images. Red when a Full build is refused while Off builds, when an exit status or stdout
    differs, when a program of >= 1M Off instructions runs Full with a ratio Off/Full below 0.99, when the geomean
    of those ratios is below 1.0, or when fewer than 3 ran (void); and red when the self-compile cost row is
    (self_compile_row: Off instructions:u of the compiler above SELF_COMPILE_MAX times the default seed)."""
    from concurrent.futures import ThreadPoolExecutor
    std = capture_bundle(_REPO).std_prefix

    def one(prog: tuple[str, str]) -> tuple:
        src = prog[1][len(_DIRECTIVE):] if prog[1].startswith(_DIRECTIVE) else prog[1]
        off = _image(compiler, std, src)
        base = _perf_count(off) if off else None
        full = _image(compiler, std, _DIRECTIVE + src) if base else None
        return prog[0], base, (_perf_count(full) or "Full image gave no count") if full else "FULL REFUSED"

    with ThreadPoolExecutor(jobs) as pool:
        rows = list(pool.map(one, programs))
    bad, big, geo = speed_verdict(rows)
    for n, r in big:
        print(f"  {'PASS' if r >= 0.99 else 'FAIL'}  RATIO {n} {r:.3f}")
    cost, said = self_compile_row(compiler)
    bad += cost
    print(f"  {'FAIL' if cost else 'PASS'}  SELF-COMPILE Off cost {said} (limit {SELF_COMPILE_MAX:.2f})")
    _report(bad, controls := _speed_controls())
    lo, hi = (min(r for _, r in big), max(r for _, r in big)) if big else (0.0, 0.0)
    print(f"SPEED-GATE programs={len(programs)} measured={sum(1 for r in rows if r[1] and not isinstance(r[2], str))} "
          f"off_outside_lane={sum(1 for r in rows if not r[1])} loops_1M={len(big)} min={lo:.3f} max={hi:.3f} "
          f"geomean={geo:.3f} self_compile={said.split()[0]} fail={len(bad) + len(controls)}")
    return 1 if bad or controls else 0


def _floor_of(text: str) -> float | None:
    m = re.search(r"(?m)^floor (\d+\.\d{3})$", text)
    return float(m.group(1)) if m else None


def speed_floors() -> tuple[float | None, float | None]:
    """(floor of the floor file in the tree, highest floor of every committed version of it); None: not readable."""
    path = _REPO / SPEED_FLOOR
    now = _floor_of(path.read_text()) if path.exists() else None
    log = subprocess.run(["git", "log", "--format=%H", "--", SPEED_FLOOR], cwd=_REPO, capture_output=True, text=True)
    if log.returncode != 0:
        return now, None
    shown = [subprocess.run(["git", "show", f"{h}:{SPEED_FLOOR}"], cwd=_REPO, capture_output=True, text=True).stdout
             for h in log.stdout.split()]
    return now, max((f for f in map(_floor_of, shown) if f is not None), default=0.0)


def quiet_why(idle: dict) -> str | None:
    """None when every CPU of idle {cpu: idle percent} is idle >= QUIET_IDLE; else why the core is not quiet."""
    busy = {c: v for c, v in idle.items() if v < QUIET_IDLE}
    return None if idle and not busy else "not a quiet core: " + ", ".join(f"cpu{c} idle {v:.1f}%" for c, v in busy.items())


def _idle(cpus: set) -> dict:
    """Idle percent (idle + iowait of /proc/stat) of each CPU of cpus over 2 s."""
    def snap() -> dict:
        rows = (ln.split() for ln in pathlib.Path("/proc/stat").read_text().splitlines() if ln.startswith("cpu"))
        return {int(f[0][3:]): (int(f[4]) + int(f[5]), sum(map(int, f[1:9]))) for f in rows
                if f[0][3:].isdigit() and int(f[0][3:]) in cpus}
    a, _, b = snap(), time.sleep(2), snap()  # left to right: a sample, 2 s, a sample
    return {c: 100.0 * (b[c][0] - a[c][0]) / max(1, b[c][1] - a[c][1]) for c in sorted(cpus)}


def _quiet_core(cpus: set) -> str | None:
    """The quiet check before one run: QUIET_TRIES checks QUIET_WAIT s apart; None when one passed, else why (void)."""
    for t in range(QUIET_TRIES):
        why = quiet_why(_idle(cpus))
        if why is None:
            return None
        time.sleep(QUIET_WAIT if t + 1 < QUIET_TRIES else 0)
    return f"void: {why} (below {QUIET_IDLE} percent in {QUIET_TRIES} checks)"


def _siblings(cpu: int) -> set:
    text = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip().split(",")
    return {cpu} | {c for part in text for c in range(int(part.split("-")[0]), int(part.split("-")[-1]) + 1)}


def speed_cycles(compiler: str, cpu: int, programs: list) -> int:
    """The cycles:u release gate (perf and a quiet core): per loop of SPEED.txt the Off and the Full image run 5 rounds
    in the palindrome order Off Full Full Off on ONE CPU (10 runs each), each run after a passed quiet check of that CPU
    and its SMT siblings (a failed check voids the rest: red rows); cycles_verdict against the floor file."""
    std = capture_bundle(_REPO).std_prefix
    images = [(n, _image(compiler, std, s), _image(compiler, std, _DIRECTIVE + s)) for n, s in programs]
    cpu = min(os.sched_getaffinity(0)) if cpu < 0 else cpu
    os.sched_setaffinity(0, {cpu})  # the images inherit the one CPU
    rows, void, cpus, checks, redo = [], None, _siblings(cpu), 0, 0
    for n, off, full in images:
        if off is None or full is None:
            rows.append((n, [], "Off build refused" if off is None else "FULL REFUSED"))
            continue
        for _ in range(SPREAD_TRIES):
            runs = {0: [], 1: []}
            for v in (0, 1, 1, 0) * 5 if void is None else ():
                void = _quiet_core(cpus)
                if void is not None:
                    break
                checks += 1
                runs[v].append(_perf_count(full if v else off, "cycles:u,instructions:u"))
            cyc = None if void or None in runs[0] + runs[1] else [[r[2] for r in runs[v]] for v in (0, 1)]
            if cyc is None or max((max(c) - min(c)) / statistics.median(c) for c in cyc) <= SPREAD_MAX:
                break
            redo += 1
        if void is not None:
            rows.append((n, [], void))
        elif None in runs[0] + runs[1]:
            rows.append((n, [], "a run did not count cycles:u over 100.00 percent of its time"))
        elif len({r[:2] for r in runs[0] + runs[1]}) != 1:
            rows.append((n, [], "exit status or stdout differs between runs or images"))
        elif any(max(r[3] for r in runs[v]) - min(r[3] for r in runs[v]) > runs[v][0][3] // 10_000 for v in (0, 1)):
            rows.append((n, [], "instructions:u of one image differ by more than 0.01 percent (a noisy run)"))
        else:
            rows.append((n, [r[2] for r in runs[0]], [r[2] for r in runs[1]]))
    floor, committed = speed_floors()
    bad, ratios, geo = cycles_verdict(rows, floor or 0.0, 0.0 if committed is None else committed)
    bad += [f"floor file {SPEED_FLOOR}: no `floor N.NNN` line"] if floor is None else []
    bad += ["the committed floors are not readable (git log)"] if committed is None else []
    for n, r, s in ratios:
        print(f"  {'PASS' if not any(b.startswith(n + ':') for b in bad) else 'FAIL'}  CYCLES {n} {r:.3f} spread={s:.4f}")
    cores = "+".join(map(str, sorted(cpus)))
    print(f"  {'FAIL' if void else 'PASS'}  quiet core: cpu {cores} idle >= {QUIET_IDLE} percent before each of {checks} runs")
    _report(bad, controls := _speed_controls())
    print(f"CYCLES-GATE cpu={cores} quiet_checks={checks} void_repetitions={redo} loops={len(programs)} measured={len(ratios)} geomean={geo:.3f} "
          f"spread_max={max((s for *_, s in ratios), default=0.0):.4f} floor={floor} committed={committed} "
          f"fail={len(bad) + len(controls)}")
    return 1 if bad or controls else 0
