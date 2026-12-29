"""Rows of the allocator-class smoke (self_host_native_alloc_bounded_smoke.py): the default-profile programs that have no
fixture file (generated_row), the rows of the ret0 opt-in and the planted changes of its --mutant mode (MUTANTS, and
MUTANT_ROWS: the rows each change must turn red). The tables of the last two and the bounded cases are data:
testdata/native_alloc_optin_rows.tsv, native_alloc_mutants.tsv, native_alloc_bounded_cases.tsv. Imported by that smoke; not a gate.
"""

import pathlib
import re

# The ret0 OPT-IN (SEAT_RULING_CLOSE_ALL section 1): the return-0 form of a user allocation call (nb_alloc_select.mind, flags
# bit 5) is on only for a source whose leading `//` block holds the exact line RET0_LINE (and no bump line). Every other image
# keeps the 0.10.4 stop at every site. NOLINE: prefix of the twin of a ret0 row read without the line; LINE_PREFIX: prefix of
# a bounded case that is a fixture with the line added (no fixture file holds the line).
RET0_LINE = "// mind: native_alloc = ret0\n"
BUMP_LINE = "// mind: native_alloc = bump\n"
NOLINE, LINE_PREFIX = "nol_", "line_"
_DATA = pathlib.Path(__file__).resolve().parent / "testdata"
_DEFAULT_FIX = _DATA / "native_alloc_default"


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
    """The twins of the ret0 rows without the line (the 0.10.4 result: the stop, exit 70 for RECLAIM, the ud2 trap for BUMP),
    the control rows of the line and the unit rows."""
    twins = {NOLINE + n: (cls, 70 if cls == "RECLAIM" else -4) for n, (cls, _) in ret0_rows.items()}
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
    "ret0_cursor": ("BUMP", 3), "ret0_ends": ("BUMP", 3), "ret0_lib": ("BUMP", -4),
    "ret0_big_r": ("RECLAIM", 3), "ret0_eleven_r": ("RECLAIM", 20), "ret0_realloc_r": ("RECLAIM", 3),
    "ret0_cursor_r": ("RECLAIM", 3), "ret0_lib_r": ("RECLAIM", 70),
    "ret0_reonly": ("BUMP", 3), "ret0_thenlib_r": ("RECLAIM", 70),
    # the failed call is in a TAIL std module (ring, sha256), far above the first seed module: the user-offset test of
    # the guard (nbas_user_site) is checked at a library body that sits near the end of the std blob
    "ret0_ringlib": ("BUMP", -4), "ret0_ringlib_r": ("RECLAIM", 70),
    "ret0_shalib": ("BUMP", -4), "ret0_shalib_r": ("RECLAIM", 70),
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
