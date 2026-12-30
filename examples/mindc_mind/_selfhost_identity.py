"""Two-compiler identity of the native-lane smokes (`--identity-vs`), its partitions and their self-tests,
and the dispatch of the compiler-only modes of native_lane_value_shapes_smoke.py. Split out of
_selfhost_sources.py (source capture and the compile helpers stay there)."""
import ast
import collections
import errno
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import tempfile
import time

from _selfhost_alloc_rows import SEAM_PARTS, SPEED_LOOPS, loop_problems, order_problems, speed_cycles, speed_ratio, without_hash  # the native_opt speed gates and row helpers
from _selfhost_sources import COMPILER_COMPONENTS, _REPO, COMPILER_UNIT_DRIVERS, SELF_MAGIC, capture_bundle, note_desc, core_limit_check, core_limit_argv, direct_compile_cli, mint_stage2, self_mode_image, start_child  # COMPILER_UNIT_DRIVERS call compiler fns: compiler source, in self mode
from _selfhost_alloc_rows import full_note_facts, full_note_selftest, is_full_source  # the native_opt Full note rule
from _selfhost_string_rows import _tsv_rows, add_string_rows_args, load_string_rows, string_rows_main
from _w8_native import _libc_admitted, group_accrows_admitted, group_kernel_change, group_kernel_reason  # admission rows; kinds 87-89


def corpus_programs(path: pathlib.Path) -> list[tuple[str, str]]:
    """(id, source) of each `=== <id> | ...` record of a native-lane corpus file."""
    out: list[tuple[str, list[str]]] = []
    for line in pathlib.Path(path).read_text().splitlines():
        if line.startswith("=== "):
            out.append((line[4:].split(" | ", 1)[0], []))
        elif out:
            out[-1][1].append(line)
    return [(name, "\n".join(body) + "\n") for name, body in out]


# Two programs the lane frame names (a raw line feed and an unknown escape inside a string literal): they ride in every
# identity run, so the rename rule below is exercised (the reference gives the generic text, the frame one lane line).
RENAMED_ROWS = (("frame/raw_newline", 'fn main() -> i64 {\n    print("ab\ncd");\n    return 0;\n}\n'),
                ("frame/escape", 'fn main() -> i64 {\n    print("a\\qb");\n    return 0;\n}\n'))
# The refusals the lane frame names: the reference prints the generic text, the candidate one lane line.
_RENAMED = re.compile(rb"^error\[native-lane\]: the program is outside candidate native-lane-v1 "
                      rb"\(lane\.string\.(?:raw_newline|escape|literal_capacity)\)[^\n]*\n$")


def _renamed_refusal(ref: tuple, cand: tuple) -> bool:
    return (ref[0] == cand[0] == 3 and ref[1] == cand[1] == b"" and b"unsupported construct" in ref[2]
            and _RENAMED.match(cand[2]) is not None)


def string_literals(source: str) -> int:
    """String literals of a source: a `"` outside a `//` comment opens one; an unescaped `"` or the
    end of the line closes it (the lexer ends a literal at its line). The ABI string of `extern "C"`
    is not a literal expression and is not counted. Counts from the text alone."""
    count = 0
    for line in source.splitlines():
        i = 0
        while i < len(line) and not line.startswith("//", i):
            if line[i] == '"':
                count += not re.search(r"\bextern\s*$", line[:i])  # `extern "C"` names an ABI: no handle
                i += 1
                while i < len(line) and line[i] != '"':
                    i += 2 if line[i] == "\\" else 1
            i += 1
    return count


def _note_seg(image: bytes) -> tuple[int, int]:
    """(offset, size) of the PT_NOTE segment; (0, 0) when there is none."""
    phoff, phnum = struct.unpack_from("<Q", image, 0x20)[0], struct.unpack_from("<H", image, 0x38)[0]
    for i in range(phnum):
        p_type, _flags, p_off, _va, _pa, p_filesz = struct.unpack_from("<IIQQQQ", image, phoff + i * 56)
        if p_type == 4:
            return p_off, p_filesz
    return 0, 0


def elf_note(image: bytes) -> bytes:
    """The bytes of the PT_NOTE segment (the 32-byte trace hash lives there); b"" when there is none."""
    off, size = _note_seg(image)
    return image[off:off + size]


def run_image(image: bytes, timeout: int = 20, args: tuple = (), env: dict | None = None) -> tuple[int, bytes] | None:
    """(exit status, stdout) of an image run with `args` (default none), no stdin and the soft core limit 1 (core_limit_argv:
    a trap starts no dump handler); None on a timeout. `env` is added to the parent environment (a row's own variables)."""
    penv = None if not env else {**os.environ, **{str(k): str(v) for k, v in env.items()}}
    with tempfile.TemporaryDirectory() as td:
        exe = pathlib.Path(td) / "image"
        exe.write_bytes(image)
        exe.chmod(0o755)
        for attempt in range(8):
            try:
                r = subprocess.run(core_limit_argv([str(exe), *args]), stdin=subprocess.DEVNULL, capture_output=True,
                                   timeout=timeout, env=penv)
                return r.returncode, r.stdout
            except subprocess.TimeoutExpired:
                return None
            except OSError as e:  # ETXTBSY: another thread forked while the file was open for writing
                if e.errno != errno.ETXTBSY or attempt == 7:
                    raise
                time.sleep(0.2)
    return None


def has_runtime_prologue(image: bytes) -> bool:
    """True when the image starts, at its ELF entry, with the allocator runtime blob of the default
    layout: `movabs r9, ST` (49 B9 <imm64>) with ST = arena base + 1 GiB - 4096. A BUMP image does not."""
    if image[:4] != b"\x7fELF":
        return False
    entry, phoff = struct.unpack_from("<Q", image, 0x18)[0], struct.unpack_from("<Q", image, 0x20)[0]
    for i in range(struct.unpack_from("<H", image, 0x38)[0]):
        p_type, _f, p_off, p_va, _pa, p_filesz = struct.unpack_from("<IIQQQQ", image, phoff + i * 56)
        if p_type == 1 and p_va <= entry < p_va + p_filesz:
            at = p_off + entry - p_va
            return image[at:at + 10] == b"\x49\xb9" + struct.pack("<Q", 0x100_0000 + (1 << 30) - 4096)
    return False


def _alloc_partition_compare(pairs: list, admitted: set[str], jobs: int, min_images: int, quiet: bool = False,
                             runner=None) -> tuple[int, str]:
    """Allocator identity: an image may differ only when the candidate starts with the runtime
    prologue and the reference does not (the program frees at a loop position, so the candidate
    chose RECLAIM). Every other image is byte-identical and every refusal repeats. A differing
    image runs to the reference exit and output, or, when the reference dies on a signal, to any
    exit of the candidate. Returns (0 | 1 | 2, census line)."""
    from concurrent.futures import ThreadPoolExecutor
    is_image = lambda r: r[0] == 0 and r[1][:4] == b"\x7fELF"
    bad, same, diff, refused = [], [], [], 0
    for name, ref, cand in pairs:
        if ref[0] < 0 or cand[0] < 0:
            bad.append(f"{name}: crash ref={ref[0]} cand={cand[0]}")
        elif not is_image(ref) and not is_image(cand):
            refused += 1
            if ref != cand:
                bad.append(f"{name}: refusal differs: ref rc={ref[0]} cand rc={cand[0]}")
        elif is_image(ref) != is_image(cand):
            bad.append(f"{name}: ref {'image' if is_image(ref) else 'refusal'}, cand {'image' if is_image(cand) else 'refusal'}")
        elif ref[1] == cand[1]:
            same.append(name)
            if has_runtime_prologue(cand[1]):
                bad.append(f"{name}: identical image that starts with the runtime prologue (an explicit-layout image)")
        elif has_runtime_prologue(cand[1]) and not has_runtime_prologue(ref[1]):
            diff.append((name, ref[1], cand[1]))
        else:
            bad.append(f"{name}: image differs ({len(ref[1])} -> {len(cand[1])} B) and the candidate does not start with the runtime prologue")
    with ThreadPoolExecutor(jobs) as pool:
        runs = list(pool.map(lambda d: ((runner or (lambda i: run_image(i, 180)))(d[1]), (runner or (lambda i: run_image(i, 180)))(d[2])), diff))
    equal = base_died = 0
    for (name, _ref, _cand), (ref_run, cand_run) in zip(diff, runs):
        if cand_run is None:
            bad.append(f"{name}: the candidate image times out")
            verdict = "CAND TIMEOUT"
        elif ref_run == cand_run:
            equal += 1
            verdict = f"run equal exit={cand_run[0]} stdout={len(cand_run[1])}B"
        elif ref_run is None or ref_run[0] < 0:
            base_died += 1
            verdict = f"reference died (rc {None if ref_run is None else ref_run[0]}), candidate exit={cand_run[0]}"
        else:
            bad.append(f"{name}: ref run exit={ref_run[0]}, cand run exit={cand_run[0]}")
            verdict = "RUN DIFFERS"
        if not quiet:
            print(f"  DIFF  {name}: prologue image, {verdict}")
    census = sorted(n for n, _, _ in diff if n in admitted)
    if not quiet:
        for b in bad:
            print("  FAIL  " + b)
        print(f"PARTITION programs={len(pairs)} identical={len(same)} prologue_changed={len(diff)} run_equal={equal} "
              f"reference_died={base_died} refusals_equal={refused} violations={len(bad)}")
        print(f"CENSUS admitted programs of the request corpus that select RECLAIM: {len(census)} {census}")
    return (1 if bad else 2 if len(same) + len(diff) < min_images else 0), f"{len(census)} {census}"


_LANE_KEY = re.compile(rb"^error\[native-lane\]: [^\n]*\(lane\.[a-z0-9_.]+\)[^\n]*\n$")
_KEY_NAME = re.compile(r"lane\.[a-z0-9_.]*[a-z0-9_]")
_AT_POS = re.compile(r"at line (\d+), column (\d+)")
# The rows of the two frame programs above state their key here (their names say it).
FRAME_KEYS = {"frame/raw_newline": "lane.string.raw_newline", "frame/escape": "lane.string.escape"}
# The host stops these programs with the key of its row; the compiler image alone names the type, or the number that is too large.
FRAME_KEYS |= {f"corpus/{n}": "lane.type.mismatch" for n in (
    "r3_wrap_through_fn", "f64_from_i64_field", "f64_match_into_i64_let", "w3_conv_f64", "w3_conv_f64_arity")}
FRAME_KEYS |= {f"examples/mindc_mind/testdata/native_record_array/{n}_refuse.mind": k for n, k in (("extent_overflow", "lane.source.number"), ("field_store", "lane.source.index"))} | {f"examples/mindc_mind/testdata/{n}.mind": "lane.call.unknown" for n in ("native_avx2/encoder_table_driver", "native_lane_values/nb_opt_level_cases", "native_lane_values/own_head_cases", "native_source_driver/note_fixture_tail")}


def _alloc_row_exits(root: pathlib.Path) -> tuple[dict[str, tuple[int, tuple]], dict[str, str]]:
    """(exits, classes) from the smoke's assignments only. classes are RECLAIM or BUMP of DEFAULT_ROWS."""
    tree = ast.parse((root / "examples/mindc_mind/self_host_native_alloc_bounded_smoke.py").read_text())
    keep = [n for n in tree.body if isinstance(n, ast.Assign) and any(getattr(x, "id", "") in ("_R", "CASES", "DEFAULT_ROWS") for x in n.targets)]
    import _selfhost_alloc_rows  # DEFAULT_ROWS reads the row tables that the smoke imports from it
    space: dict = {k: v for k, v in vars(_selfhost_alloc_rows).items() if k.isupper()}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "allocator rows", "exec"), space)
    bounded = {f"examples/mindc_mind/testdata/native_alloc_bounded/{n}.mind": (v[0], ()) for n, v in space["CASES"].items()}
    default = {f"examples/mindc_mind/testdata/native_alloc_default/{n}.mind": (v[1], v[3]) for n, v in space["DEFAULT_ROWS"].items()}
    classes = {f"examples/mindc_mind/testdata/native_alloc_default/{n}.mind": v[0] for n, v in space["DEFAULT_ROWS"].items()}
    return bounded | default, classes


def _add_keys(keys: dict, pos: dict, name: str, blob: str) -> None:
    """Record the lane keys of one row text, and the line and column when that text states them."""
    found = _KEY_NAME.findall(blob or "")
    if not found:
        return
    keys[name].update(found)
    at = _AT_POS.search(blob)
    if at:
        pair = (int(at.group(1)), int(at.group(2)))
        for key in found:
            pos[name].setdefault(key, set()).add(pair)


def _row_facts(root: pathlib.Path, source: dict[str, str]) -> dict:
    """Keys, positions, libc admissions, allocator exits and classes, and the std prefix, from row data."""
    mind = root / "examples/mindc_mind"
    keys: dict[str, set[str]] = collections.defaultdict(set)
    pos: dict[str, dict] = collections.defaultdict(dict)
    rows = ast.literal_eval((mind / "testdata/native_libc_rows/ROWS.txt").read_text())
    for r in rows:
        if r.get("fixture") and r.get("refusal"):
            _add_keys(keys, pos, f"examples/mindc_mind/{r['fixture']}", r["refusal"])
    for r in _tsv_rows(mind / "native_libc_abi_rows.tsv", ("name", "kind", "ret", "fixture", "code", "selfhost")):
        _add_keys(keys, pos, f"examples/mindc_mind/testdata/native_libc_binding/{r['fixture']}", r["selfhost"])
    for line in (root / "tests/fixtures/native_lane/request_corpus.txt").read_text().splitlines():
        if line.startswith("=== ") and " | refused=" in line:
            _add_keys(keys, pos, "corpus/" + line[4:].split(" | ")[0], line.split(" | ")[1])
    _add_keys(keys, pos, "examples/mindc_mind/testdata/native_libc_io/generated_source.mind",
              (mind / "testdata/native_libc_io/identity_row.txt").read_text())
    srows = load_string_rows(root)
    by_text = {srows.programs[r["id"]].decode().strip(): r["key"] for r in srows.rows if r["key"] and r["id"] in srows.programs}
    for name, text in source.items():
        keys[name].update(k for k in [by_text.get(text.strip()), FRAME_KEYS.get(name)] if k)
    libc, admit = _libc_admitted(rows + group_accrows_admitted() + [{"fixture": f"testdata/native_misc/{n}.mind", "expect_exit": e} for n, e in (("a2_refuse_src_unannotated", 45), ("a8_refuse_constexpr", 3))] + ast.literal_eval((mind / "testdata/native_lsra/ROWS.txt").read_text()))
    exits = {"corpus/" + line[4:].split(" | ")[0]: (int(line.split(" | ")[1][5:]), ())
             for line in (root / "tests/fixtures/native_lane/request_corpus.txt").read_text().splitlines()
             if line.startswith("=== ") and line.split(" | ")[1].startswith("exit=")}
    alloc, alloc_class = _alloc_row_exits(root)
    frozen = {n: {k: frozenset(v) for k, v in d.items()} for n, d in pos.items()}
    return {"libc": libc, "admit": admit, "keys": {n: frozenset(k) for n, k in keys.items()}, "pos": frozen,
            "alloc": exits | alloc, "alloc_class": alloc_class,
            "std": capture_bundle(root).std_prefix.decode(errors="replace"), "rust_ref": _rust_ref_of(root), "gap_rows": _NOTE_GAP_ROWS,
            "code_rows": _code_rows(mind / "testdata/native_lane_values/CODE_ROWS.tsv")}


def _code_rows(path: pathlib.Path) -> dict[str, tuple[str, int | None]]:
    """{program: (SHA-256 of its code, the exit that its case states when an older image gave another one, else None)}"""
    rows = [ln.split("\t") for ln in path.read_text().splitlines() if ln and ln[0] != "#"]
    if len({r[0] for r in rows}) != len(rows) or any(len(r) != 3 or len(r[1]) != 64 for r in rows):
        raise ValueError(f"{path}: a name twice, or a row that is not a name, a SHA-256 and an exit")
    return {n: (code, None if want == "-" else int(want)) for n, code, want in rows}


# The classes of the merged identity partition. Every program of a pair list is in exactly one.
MERGED_CLASSES = ("identical", "literal handle", "alloc prologue", "named refusal", "refusal equal",
                  "newly admitted", "refused by its row", "group kernel", "generic text",
                  "user allocation returns 0", "checked record note", "note gap by its row",
                  "source note", "code by its row", "native_opt full")
# Row TWIN-DUP-STRUCT-NOTE (0.10.7): a unit input with ONE struct name declared twice gets an image whose PT_NOTE is not the Rust
# reference hash (the 0.10.5 seed too). These 2 rows are the whole table; a row whose note equals the reference is red.
_NOTE_GAP_ROWS = {"corpus/sc_Value": "53dba9a0e45823ba9ff7113ca02391c95098615ee9fc8c57de5f1d457ffa36c3",
                  "corpus/ds_used": "8bebec5e54aa4e6080eb844f02a9232e4571ace393c6a7669da5a29efa9edb34"}
# The generic refusal text lost its back-end advice (native string rung 1); the rest of the report is unchanged.
_GENERIC_OLD = b"error[backend-native]: unsupported construct; use --backend=mlir\n"
_GENERIC_NEW = b"error[backend-native]: unsupported construct\n"
# A string-family key needs no row when the line the report names holds the construct of that key.
_STRING_CONSTRUCT = {"lane.string.result": re.compile(r"->\s*String\b"),
                     "lane.string.binding": re.compile(r"\blet\s+(?:mut\s+)?\w+\s*(?::\s*String\b|=\s*\")"),
                     "lane.string.const": re.compile(r"\bconst\s+\w+\s*:\s*String\b")}
_AT_LINE = re.compile(rb" at line (\d+), column \d+ of the composed user image")
_STD_FN = re.compile(rb"\) in fn `([A-Za-z0-9_]+)` in the std region\.")  # a std site: the line that declares the fn
_CALLS = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def _strip_code(text: str) -> str:
    """Source with // comments and string literals removed, so a brace walk sees code."""
    out = []
    for line in text.splitlines():
        cut = line.split("//", 1)[0]
        out.append(re.sub(r'"(?:\\.|[^"\\])*"', '""', cut))
    return "\n".join(out)


def _fn_bodies(text: str) -> dict[str, str]:
    """{fn name: body} of `text`. A large text (the std prefix) is cached; user texts are not."""
    cache = _fn_bodies.__dict__.setdefault("_c", {})
    if len(text) > 10000 and text in cache:
        return cache[text]
    code, bodies = _strip_code(text), {}
    for m in re.finditer(r"(?:pub\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code):
        i = code.find("{", m.end())
        if i < 0:
            continue
        depth, j = 0, i
        while j < len(code):
            depth += (code[j] == "{") - (code[j] == "}")
            if depth == 0:
                bodies[m.group(1)] = code[i + 1:j]
                break
            j += 1
    if len(text) > 10000:
        cache[text] = bodies
    return bodies


def _hot_fragments(body: str) -> list[str]:
    """A while condition and body, and a for body. A for bound runs once, before the loop."""
    hot, i = [], 0
    while True:
        m = re.search(r"\b(while|for)\b", body[i:])
        if not m:
            return hot
        kind, start = m.group(1), i + m.end()
        brace = body.find("{", start)
        if brace < 0:
            return hot
        depth, j = 1, brace + 1
        while j < len(body) and depth:
            depth += (body[j] == "{") - (body[j] == "}")
            j += 1
        if kind == "while":
            hot.append(body[start:brace])
        hot.append(body[brace + 1:j - 1])
        i = j


def _reaches(user: str, std: str, target: str) -> bool:
    """True when `target` is reachable from main, or from every user fn when there is no main."""
    ub, sb = _fn_bodies(user), _fn_bodies(std) if std else {}
    stack, seen = (["main"] if "main" in ub else list(ub)), set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        body = ub.get(name, sb.get(name, ""))
        for call in _CALLS.findall(body):
            if call == target:
                return True
            if call not in seen and (call in ub or call in sb):
                stack.append(call)
    return False


def _frees_at_loop(user: str, std: str) -> bool:
    """True when __mind_free is at a loop position, or in a user or std fn reached from one."""
    ub = _fn_bodies(user)
    hot = [frag for body in ub.values() for frag in _hot_fragments(body)]
    if not hot:
        return False
    blob = "\n".join(hot)
    if "__mind_free" in blob:
        return True
    sb = _fn_bodies(std) if std else {}
    stack, seen = list(_CALLS.findall(blob)), set()
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        body = ub.get(name, sb.get(name))
        if body is None:
            continue
        if "__mind_free" in body:
            return True
        stack.extend(_CALLS.findall(body))
    return False


def _bump_directive(text: str) -> bool:
    """True when the leading comment block of the user region says `native_alloc = bump`."""
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if not s.startswith("//"):
            return False
        if re.search(r"\bnative_alloc\s*=\s*bump\b", s):
            return True
    return False


def _prologue_ok(name: str, text: str, facts: dict) -> bool:
    """RECLAIM, or a free at a loop position when neither the row nor the leading directive says BUMP."""
    cls = (facts.get("alloc_class") or {}).get(name)
    if cls == "RECLAIM":
        return True
    if cls == "BUMP" or _bump_directive(text):
        return False
    return _frees_at_loop(text, facts.get("std", ""))


def _accepts_key(name: str, cand_key: str, err: bytes, stated: frozenset, facts: dict) -> bool:
    """The candidate key is one the row states, and at a position the row states when the row states one."""
    if cand_key not in stated:
        return False
    poses = (facts.get("pos") or {}).get(name, {}).get(cand_key)
    if not poses:
        return True
    at = _AT_POS.search(err.decode(errors="replace"))
    return at is not None and (int(at.group(1)), int(at.group(2))) in poses


def _construct_key(text: str, err: bytes, key: str, std: str = "") -> frozenset:
    """{key} when the named line holds the string construct; a std site (no line) when that fn is reached
    and a code line of its body, from its declaration to its closing brace at column 1, holds it."""
    at, fn, lines = _AT_LINE.search(err), _STD_FN.search(err), text.splitlines()
    if fn and not at:
        called = fn[1].decode()
        decl = re.compile(r"\s*(?:pub\s+)?fn\s+" + re.escape(called) + r"\s*\(")
        std_lines = std.splitlines()
        start = next((i for i, ln in enumerate(std_lines) if decl.match(ln)), None)
        if start is None or not _reaches(text, std, called) or key not in _STRING_CONSTRUCT:
            return frozenset()
        end = next((j for j in range(start + 1, len(std_lines)) if std_lines[j].startswith("}")), len(std_lines) - 1)
        body = (ln.split("//", 1)[0] for ln in std_lines[start:end + 1])
        return frozenset({key}) if any(_STRING_CONSTRUCT[key].search(ln) for ln in body) else frozenset()
    if key not in _STRING_CONSTRUCT or not at or not 0 < int(at[1]) <= len(lines):
        return frozenset()
    return frozenset({key}) if _STRING_CONSTRUCT[key].search(lines[int(at[1]) - 1]) else frozenset()


def _merged_class_of(name: str, text: str, ref: tuple, cand: tuple, facts: dict) -> tuple[str | None, str]:
    """(class, why). None is a violation. A class accepts a difference only for the reason it names."""
    is_image = lambda r: r[0] == 0 and r[1][:4] == b"\x7fELF"
    lits = string_literals(text)
    cand_key = (_KEY_NAME.findall(cand[2].decode(errors="replace")) or [""])[0] if _LANE_KEY.match(cand[2]) else ""
    stated = facts["keys"].get(name, frozenset()) | _construct_key(text, cand[2], cand_key, facts.get("std", ""))
    if ref[0] < 0 or cand[0] < 0:
        return None, f"crash ref={ref[0]} cand={cand[0]}"
    if not is_image(ref) and not is_image(cand):
        if ref == cand:
            return "refusal equal", ""
        if ref[0] == cand[0] == 3 and ref[1] == cand[1] == b"" and _GENERIC_OLD in ref[2] \
                and ref[2].replace(_GENERIC_OLD, _GENERIC_NEW, 1) == cand[2]:
            return "generic text", ""
        if ref[0] == cand[0] == 3 and ref[1] == cand[1] == b"" and cand_key:
            if _accepts_key(name, cand_key, cand[2], stated, facts):
                return "named refusal", cand[2].decode(errors="replace").strip()
            return None, (f"candidate key {cand_key}, its row states {sorted(stated) or 'no lane key'}; reference: "
                          + ref[2].decode(errors="replace").strip()[:70])
        return None, f"refusal differs: ref rc={ref[0]} cand rc={cand[0]}"
    if is_image(ref) and not is_image(cand):
        if cand[0] == 3 and cand[1] == b"" and _accepts_key(name, cand_key, cand[2], stated, facts):
            return "refused by its row", cand[2].decode(errors="replace").strip()
        return None, f"ref image, cand refusal {cand_key or cand[2][:60]!r}; its row states {sorted(stated) or 'no lane key'}"
    if not is_image(ref):
        if name in facts["libc"] and ref[0] == 3 and ref[1] == b"" and b"unsupported construct" in ref[2]:
            return "newly admitted", f"candidate image {len(cand[1])} B"
        return None, "ref refusal, cand image"
    if name in facts.get("full", {}):  # a Full image carries the Full note form; it runs as the reference runs
        why = facts["full"][name]
        return (None, f"native_opt full note: {why}") if why else ("identical", "") if ref[1] == cand[1] else ("native_opt full", "")
    ref_pro, cand_pro = has_runtime_prologue(ref[1]), has_runtime_prologue(cand[1])
    if ref[1] == cand[1]:
        if lits:
            return None, f"{lits} string literal(s) in the text, image unchanged"
        return ("identical", "") if not cand_pro else (None, "identical image that starts with the runtime prologue")
    if lits and cand_pro == ref_pro:
        return "literal handle", f"{lits} literal(s)"
    if not lits and cand_pro and not ref_pro and _prologue_ok(name, text, facts):
        return "alloc prologue", ""
    if not lits and cand_pro == ref_pro and group_kernel_change(text):
        return "group kernel", "kind 87 / 88 probe-skip contract"
    if not lits and _source_note(ref[1], cand[1], text, facts):
        return "source note", "the same code; the PT_NOTE is type 2, the hash of the source"
    if not lits and cand_pro == ref_pro and (row := facts.get("code_rows", {}).get(name)):
        code = hashlib.sha256(_no_note(_frozen_native_oracle.without_gnu_stack(cand[1]))).hexdigest()
        return ("code by its row", code[:16]) if code == row[0] else (None, f"its code {code} is not the code of its row")
    if not lits and cand_pro == ref_pro and _user_alloc(text):
        return "user allocation returns 0", "an allocation call in user code, no bump directive"
    if not lits and (note_class := _checked_record_note(name, ref[1], cand[1], text, facts)):
        return note_class, "the PT_NOTE is " + ("the Rust reference hash of this input" if note_class[0] == "c" else "the stored note of its row")
    if lits:
        return None, f"{lits} literal(s) AND a prologue change: in two classes"
    return None, f"image differs ({len(ref[1])} -> {len(cand[1])} B) and the candidate does not start with the runtime prologue"


def _rust_ref_of(root: pathlib.Path):
    """text -> (trace hash, mic@3 bytes) that the Rust reference generator (tests/_ref_mic3_dump.rs, the method of
    derive_rust_ref_notes) gives for the same input now, or None when it gives none. Run only for a candidate class."""
    from _mindfuzz_twin_emit import RustRef
    reference = RustRef(root)

    def of(text: str) -> tuple[bytes, bytes] | None:
        with tempfile.TemporaryDirectory() as td:
            note, mic3 = reference.seeded_note(text, pathlib.Path(td)), pathlib.Path(td, "ref", "rust_main.mic3")
            return (note, mic3.read_bytes()) if note and mic3.is_file() else None
    return of


def _checked_record_note(name: str, ref: bytes, cand: bytes, text: str, facts: dict) -> str | None:
    """Class `checked record note`, or `note gap by its row`, else None. (a) The PT_NOTE is at the same place, and the bytes outside
    its 32-byte descriptor are equal. (b) The candidate descriptor is the trace hash that the Rust reference gives for this input
    (measured now, never stored: that is the wedge). (c) The reference bytes hold the callee `__mind_alloc_checked`. A program with
    a row (gap_rows) is in the second class only when its descriptor IS the row note and is NOT the reference hash."""
    (off, size), rust_ref = _note_seg(cand), facts.get("rust_ref")
    end = off + size
    if (rust_ref is None or size < 32 or _note_seg(ref) != (off, size)
            or ref[:end - 32] != cand[:end - 32] or ref[end:] != cand[end:]):
        return None
    rust, row = rust_ref(text), facts.get("gap_rows", {}).get(name)
    if rust is None or b"__mind_alloc_checked" not in rust[1]:
        return None
    note = cand[end - 32:end]
    if row is None:
        return "checked record note" if note == rust[0] else None
    return "note gap by its row" if note.hex() == row and note != rust[0] else None


def _no_note(image: bytes) -> bytes:
    off, size = _note_seg(image)
    return image[:off] + image[off + size:]


def _source_note(ref: bytes, cand: bytes, text: str, facts: dict) -> bool:
    """Class `source note`: each byte outside of the PT_NOTE is equal, and the candidate note has type 2 (word 3) and is the SHA-256 of
    the text that the compiler read, the std prefix and the program."""
    (off, size), std = _note_seg(cand), facts.get("std", "").encode()
    return (size >= 44 and _note_seg(ref) == (off, size) and _no_note(ref) == _no_note(cand)
            and struct.unpack_from("<I", cand, off + 8)[0] == 2
            and cand[off + size - 32:off + size] == hashlib.sha256(std + text.encode()).digest())


def _user_alloc(text: str) -> bool:
    """The user text holds an allocation call outside a comment and no bump directive (flags bit 5)."""
    from _selfhost_alloc_rows import user_alloc
    return user_alloc(text.encode())


def _ret0_stopped(name: str, ref_run: tuple, cand_run: tuple, facts: dict) -> bool:
    """The reference stopped at the allocator (the ud2 stop, signal 4, or exit 70) and the candidate printed the same bytes
    first. A program with a default-layout allocator row must end as that row states instead (row_exit)."""
    return (ref_run[0] in (-4, 70) and cand_run[1].startswith(ref_run[1])
            and name not in (facts.get("alloc_class") or {}))


def _merged_partition(source: dict[str, str], pairs: list, facts: dict, jobs: int, min_images: int,
                      quiet: bool = False, runner=None) -> int:
    """One partition. Each differing program is in one class; images run equal (or the reference dies and
    the candidate exits as its row states); a newly admitted image runs under its row environment.
    0 = no violation, 1 = a violation, 2 = fewer than `min_images` images compared (or, against an older reference, no difference)."""
    from concurrent.futures import ThreadPoolExecutor
    run = runner or (lambda image, args=(), env=None: run_image(image, 180, args, env))

    def row_exit(name: str, image: bytes, plain) -> bool:  # the candidate ends as its allocator row states
        want, args = facts["alloc"].get(name, (None, ()))
        got = run(image, args) if args else plain
        return want is not None and got is not None and got[0] == want
    members: dict[str, list] = {c: [] for c in MERGED_CLASSES}
    bad: list[str] = []
    for name, ref, cand in pairs:
        cls, why = facts.get("class_of", _merged_class_of)(name, source[name], ref, cand, facts)  # the reference of the release has a rule of its own
        if cls is None:
            bad.append(f"{name}: {why}")
        else:
            members[cls].append((name, why, ref, cand))
    diff = [("literal handle", *m) for m in members["literal handle"]] + [("alloc prologue", *m) for m in members["alloc prologue"]]
    diff += [("group kernel", *m) for m in members["group kernel"]]  # both images run; exit status equal, stdout may differ
    diff += [("user allocation returns 0", *m) for m in members["user allocation returns 0"]]  # run equal, or its row
    diff += [("code by its row", *m) for m in members["code by its row"]]  # run equal, or the exit of its row (the older image was wrong)
    diff += [("native_opt full", *m) for m in members["native_opt full"]]  # both images run; exit status and stdout equal
    with ThreadPoolExecutor(jobs) as pool:
        stated = lambda m: m[0] == "code by its row" and facts["code_rows"][m[1]][1] is not None  # the older image was wrong or hangs
        runs = list(pool.map(lambda m: (None if stated(m) else run(m[3][1]), run(m[4][1])), diff))
    equal = died = 0
    for (cls, name, _why, ref, cand), (ref_run, cand_run) in zip(diff, runs):
        if cls in ("literal handle", "user allocation returns 0") and elf_note(ref[1]) != elf_note(cand[1]):
            bad.append(f"{name}: the PT_NOTE differs (the {cls} class must not move the trace hash)")
            verdict = "NOTE DIFFERS"
        elif cls == "code by its row" and cand_run is not None and cand_run[0] == facts["code_rows"][name][1]:
            died += 1
            verdict = f"candidate exit {cand_run[0]} = its row, the reference has another value"
        elif ref_run is None or cand_run is None:
            bad.append(f"{name}: an image did not finish (ref {'timeout' if ref_run is None else ref_run[0]}, "
                       f"cand {'timeout' if cand_run is None else cand_run[0]})")
            verdict = "UNRUN"
        elif ref_run == cand_run:
            equal += 1
            verdict = "run equal" if ref_run is None else f"run equal exit={ref_run[0]} stdout={len(ref_run[1])}B"
        elif cls == "group kernel" and cand_run[0] == ref_run[0] == 0:
            verdict = f"exit 0 both, stdout {len(ref_run[1])} -> {len(cand_run[1])} B (the value-shape row checks the bytes)"
        elif cls == "group kernel" and (reason := group_kernel_reason(name, ref_run, cand_run)):
            verdict = f"named reason: {reason}; ref exit={ref_run[0]}, cand exit={cand_run[0]} stdout={len(cand_run[1])} B = its row"
        elif ref_run[0] < 0 and row_exit(name, cand[1], cand_run):
            died += 1
            verdict = f"reference died (signal {-ref_run[0]}), candidate exit = its row {facts['alloc'][name]}"
        elif cls == "user allocation returns 0" and ref_run[0] == 70 and row_exit(name, cand[1], cand_run):
            died += 1
            verdict = f"reference stopped (exit 70), candidate exit = its row {facts['alloc'][name]}"
        elif cls == "user allocation returns 0" and _ret0_stopped(name, ref_run, cand_run, facts):
            died += 1
            verdict = f"reference stopped at the allocator (rc {ref_run[0]}), the user call returned 0: candidate exit={cand_run[0]}"
        else:
            bad.append(f"{name}: ref run exit={ref_run[0]} stdout={len(ref_run[1])} B, cand run exit={cand_run[0]} stdout={len(cand_run[1])} B")
            verdict = "RUN DIFFERS"
        if not quiet:
            print(f"  DIFF  [{cls}] {name}: image {len(ref[1])} -> {len(cand[1])} B, {verdict}")
    for name, _why, _ref, cand in members["newly admitted"]:
        spec = (facts.get("admit") or {}).get(name)
        if not spec:
            bad.append(f"{name}: newly admitted with no exit in its row")
            continue
        for want, env, args, out in spec:  # each admission row: its arguments, its exit, its stdout when it states one
            got = run(cand[1], args, env)
            if got is None or got[0] != want:
                bad.append(f"{name}: admitted image {list(args)} exit {None if got is None else got[0]}, its row states {want}")
            elif out is not None and got[1] != out:
                bad.append(f"{name}: admitted image {list(args)} exit {got[0]}, its row states {want}; "
                           f"stdout {len(got[1])} B differs from the {len(out)} B of its row")
    if not quiet:
        for name, why, *_ in members["named refusal"]:
            print(f"  NAMED {name}: {why}")
        for name, why, *_ in members["newly admitted"]:
            print(f"  ADMIT {name}: {why}")
        for name, why, *_ in members["refused by its row"]:
            print(f"  ROWREF {name}: {why}")
        for cls in ("checked record note", "note gap by its row"):
            for name, why, _ref, cand in members[cls]:
                print(f"  NOTE  [{cls}] {name}: {why}; note={elf_note(cand[1])[-32:].hex()[:16]}")
        for b in bad:
            print("  FAIL  " + b)
        bad_names = {b.split(": ", 1)[0] for b in bad}
        for c in MERGED_CLASSES:
            for name, _why, *_rest in members[c]:
                if name not in bad_names:
                    print(f"  PASS  {name}")
        for c in MERGED_CLASSES:
            print(f"CLASS {c}: {len(members[c])}")
    violations = len(bad)
    images = len(members["identical"]) + len(diff)
    if not quiet:
        print(f"PARTITION programs={len(pairs)} run_equal={equal} reference_died={died} of {len(diff)} violations={violations}")
    return 1 if violations else 2 if images < min_images or (not diff and "class_of" not in facts) else 0


def _identity_pairs(reference: str, candidate: str, extra, root: pathlib.Path, jobs: int, self_mode: bool):
    """(programs, std prefix, pairs): every program fed to both ELFs (direct_compile's stdin protocol);
    a pair is (name, (rc, stdout, stderr) of the reference in the present layout (laid_out_now), the same of the candidate)."""
    from concurrent.futures import ThreadPoolExecutor
    programs = [("corpus/" + n, s) for n, s in corpus_programs(root / "tests/fixtures/native_lane/request_corpus.txt")]
    programs += [(f.relative_to(root).as_posix(), f.read_text()) for f in sorted((root / "examples/mindc_mind/testdata").glob("native_*/*.mind"))]
    programs += [("smoke/" + n, s) for n, s in extra]
    programs += list(RENAMED_ROWS)
    std = capture_bundle(root).std_prefix

    def feed(compiler: str, source: str, prefix: bytes = b"", unit: bool = False) -> tuple[int, bytes, bytes]:
        data = std + source.encode()
        image = struct.pack("<qq", len(std), len(data)) + data
        r = start_child([compiler], self_mode_image(image, pathlib.Path(compiler)) if unit else prefix + image,
                           capture_output=True, timeout=600)
        return r.returncode, r.stdout, r.stderr

    cand_prefix = SELF_MAGIC if self_mode else b""  # a measurement of the magic, never a fixture default
    with ThreadPoolExecutor(jobs) as pool:  # a compiler-unit driver is compiler source: self mode, through the helper
        pairs = list(pool.map(lambda p: (p[0], _frozen_native_oracle.laid_out_now(feed(reference, p[1], unit=p[0] in COMPILER_UNIT_DRIVERS)),
                                         feed(candidate, p[1], cand_prefix, p[0] in COMPILER_UNIT_DRIVERS)), programs))
    return programs, std, pairs, lambda text: feed(candidate, text, cand_prefix)


def identity_compare(reference: str, candidate: str | None, extra: list[tuple[str, str]] = (),
                     repo: pathlib.Path = _REPO, jobs: int = 4, min_images: int = 30, self_mode: bool = False) -> int:
    """Two-compiler identity of the request corpus, of testdata/native_*/*.mind and of `extra`.
    An image must repeat byte for byte; a refusal must repeat, except the generic text of a string
    refusal may become its lane key (TEXT); a crash fails. `self_mode` sends MINDSLF to the candidate
    only. 0 = hold, 1 = a difference, 2 = fewer than `min_images` images. `string-literal` uses
    `_partition_compare`, `alloc-prologue` uses `_alloc_partition_compare` after its planted check,
    and `merged` uses `_merged_partition` (0 means violations 0)."""
    if not candidate:
        print("BLOCKED: --identity-vs needs --compiler ELF (the candidate)")
        return 2
    if not core_limit_check(run_image):  # it printed its FAIL line
        return 1
    root = pathlib.Path(repo)
    programs, std, pairs, compile_cand = _identity_pairs(reference, candidate, extra, root, jobs, self_mode)
    notes, types = full_note_facts(dict(programs), pairs, std, compile_cand, jobs)  # Full image -> '' or why
    print(f"FULL-NOTES programs={len(notes)} type1={types[1]} type2={types[2]} wrong={sum(1 for w in notes.values() if w)}: "
          "Full note == sha256(base note || directive)")
    if not full_note_selftest() or not types[1] or not types[2]:
        print("FAIL  the Full note rule missed a planted break, or no type 1 and type 2 Full image was compared")
        return 1
    if os.environ.get("MIND_IDENTITY_PARTITION") == "merged":
        if not _merged_selftest():
            print("FAIL  the merged partition rule did not catch its planted breaks")
            return 1
        return _merged_partition(dict(programs), pairs, {**_row_facts(root, dict(programs)), "full": notes}, jobs, min_images)
    if os.environ.get("MIND_IDENTITY_PARTITION") == "string-literal":
        return _partition_compare(dict(programs), pairs, string_literals(std.decode()), jobs, min_images)
    if os.environ.get("MIND_IDENTITY_PARTITION") == "alloc-prologue":
        if not _alloc_partition_selftest():
            print("FAIL  the allocator partition rule did not catch its planted stray difference")
            return 1
        header = [line for line in (root / "tests/fixtures/native_lane/request_corpus.txt").read_text().splitlines() if line.startswith("=== ")]
        admitted = {"corpus/" + h[4:].split(" | ")[0] for h in header if not h.split(" | ")[1].startswith("refused=")}
        return _alloc_partition_compare(pairs, admitted, jobs, min_images, runner=lambda i: run_image(i, 180))[0]
    bad = []
    renamed = []  # rows whose refusal TEXT changed to a lane key (the generic text became a named one)
    groups: dict[str, list[int]] = {}  # source group -> [programs, images_equal, refusals_equal]
    source, full_images, full_runs = dict(programs), [0, 0], []  # Full images: [differ, equal]; the differing ones run
    is_image = lambda r: r[0] == 0 and r[1][:4] == b"\x7fELF"
    for name, ref, cand in pairs:
        # A program with the native_opt line is Full: its image may change with the passes, never its admission.
        full = is_full_source(source.get(name, ""))
        group = groups.setdefault("full" if full else name.split("/", 1)[0] if name.startswith(("corpus/", "smoke/", "frame/")) else "testdata", [0, 0, 0])
        group[0] += 1
        if ref[0] < 0 or cand[0] < 0:
            bad.append(f"{name}: crash ref={ref[0]} cand={cand[0]}")
        elif full and is_image(ref) and is_image(cand):
            full_images[ref == cand] += 1
            if notes.get(name):
                bad.append(f"{name}: native_opt full note: {notes[name]}")
            elif ref != cand:
                full_runs.append((name, ref[1], cand[1]))
        elif ref != cand and _renamed_refusal(ref, cand):
            renamed.append(f"{name}: {cand[2].decode(errors='replace').strip()}")
            group[2] += 1
        elif ref != cand:
            bad.append(f"{name}: ref rc={ref[0]} {len(ref[1])} B, cand rc={cand[0]} {len(cand[1])} B")
        else:
            group[1 if ref[0] == 0 and ref[1][:4] == b"\x7fELF" else 2] += 1
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(jobs) as pool:  # a differing Full image runs as the reference image runs
        for (name, ri, ci), (a, b) in zip(full_runs, pool.map(lambda r: (run_image(r[1], 180), run_image(r[2], 180)), full_runs)):
            if a is None or a != b:
                bad.append(f"{name}: Full image run {b and b[0]}, reference run {a and a[0]}: the passes moved the behaviour")
    # Pairs testdata/native_lsra/X_off.mind, X_full.mind (= the line + X_off): the Off note equals the reference note and
    # the Full note differs from it (its form is checked above for every Full image, type 1 and type 2).
    imgs = {n: (r[1], c[1]) for n, r, c in pairs if is_image(r) and is_image(c)}
    note_pairs = [(n, n[:-len("_full.mind")] + "_off.mind") for n in imgs if "/native_lsra/" in n and n.endswith("_full.mind")]
    for full_name, off_name in note_pairs:
        off, full = note_desc(imgs[off_name][1]) if off_name in imgs else None, note_desc(imgs[full_name][1])
        if not off or not full or off == full or note_desc(imgs[off_name][0]) != off:
            bad.append(f"{full_name}: notes Off {off and off[1].hex()[:16]} Full {full and full[1].hex()[:16]}: Off must equal the reference, Full differ")
    if not note_pairs:
        bad.append("native_lsra: no Off/Full pair: the note test compared nothing")
    print(f"NOTE-PAIRS {len(note_pairs)} runs={len(full_runs)}: Off note == reference note, Full note != Off note")
    print(f"FULL programs={groups.get('full', [0])[0]} images_differ={full_images[0]} images_equal={full_images[1]}")
    for r in renamed:
        print("  TEXT  " + r)
    for b in bad:
        print("  FAIL  " + b)
    for g, (n, i, r) in sorted(groups.items()):
        print(f"  {g}: programs={n} images_equal={i} refusals_equal={r}")
    images = sum(g[1] for g in groups.values())
    print(f"IDENTITY programs={len(programs)} images_equal={images} "
          f"refusals_equal={sum(g[2] for g in groups.values())} differ={len(bad)} text_renamed={len(renamed)}")
    return 1 if bad else 2 if images < min_images else 0


def speed_programs(nfuzz: int) -> list[tuple[str, str]]:
    """The programs of the instructions:u gate: the request corpus, the loops of SPEED.txt and nfuzz fuzz programs."""
    import mindfuzz_self_host as fz
    gen = fz.Gen(11)
    progs = corpus_programs(_REPO / "tests/fixtures/native_lane/request_corpus.txt") + corpus_programs(_REPO / SPEED_LOOPS)
    return progs + [(f"fuzz/{i}", fz.emit_program(gen.program())) for i in range(nfuzz)]


def add_selfhost_args(ap) -> None:
    """The compiler-only modes of native_lane_value_shapes_smoke.py (no mindc binary needed)."""
    ap.add_argument("--mint-stage2", metavar="OUT")
    ap.add_argument("--home-slots", metavar="COMPILER", help="a compiler of --mint-switch nbhp_test_mode=1: the functions of the compiler source that keep their slots at level full are those of HOME_SLOTS.txt")
    ap.add_argument("--assert-fixed-point", action="store_true")
    ap.add_argument("--mint-switch", action="append", default=[], metavar="FN=DIGIT",
                    help="test only: mint a measuring compiler (nbo_test_mode=1 poison, nbo_pass_mask=1|2|4 one pass)")
    ap.add_argument("--direct-compile", metavar="PROG")
    ap.add_argument("--self-test", action="store_true")  # each mint mutant must turn its rows red
    ap.add_argument("--identity-vs", metavar="REF_ELF", help="a compiler ELF, or `release`: the seed that testdata/IDENTITY_REFERENCE.txt names")
    ap.add_argument("--self-mode", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--speed-ratio", type=int, metavar="NFUZZ",
                    help="test only: Off/Full instructions:u gate of --compiler (request corpus + NFUZZ fuzz)")
    ap.add_argument("--speed-cycles", type=int, metavar="CPU",
                    help="release gate: Off/Full cycles:u of --compiler on the SPEED.txt loops on a quiet CPU (-1: first allowed)")
    add_string_rows_args(ap)


def home_slots(compiler: pathlib.Path) -> int:
    """The functions of the compiler's own source that have a register plan and keep their slots at level full, because the
    proof of the final code does not know an instruction of theirs: the names of testdata/native_lsra/HOME_SLOTS.txt, no other."""
    here = pathlib.Path(__file__).parent
    bundle = capture_bundle(_REPO, COMPILER_COMPONENTS)
    lo, _ = struct.unpack("<qq", bundle.stdin_image[:16])
    text = bundle.stdin_image[16:]
    text = text[:lo] + b"// mind: native_opt = full\n" + text[lo:]
    ran = start_child([str(compiler)], self_mode_image(struct.pack("<qq", lo, len(text)) + text, compiler), capture_output=True, timeout=900)
    found = sorted(re.findall(r"opt\.home\.unknown: (?:pub )?fn (\w+)", ran.stderr.decode(errors="replace")))
    pinned = [r for r in (here / "testdata/native_lsra/HOME_SLOTS.txt").read_text().split("\n") if r and not r.startswith("#")]
    made = ran.returncode == 0 and ran.stdout[:4] == b"\x7fELF"
    print(f"home slots: image {made}, {len(found)} functions keep their slots {found}, pinned {pinned}")
    return 0 if made and found == pinned else 1


def selfhost_modes_main(args, extra: list[tuple[str, str]]) -> int | None:
    """Run the compiler-only mode asked for; None when none was (`extra`: more identity programs)."""
    if args.home_slots:
        return home_slots(pathlib.Path(args.home_slots))
    if args.mint_stage2:
        digest = mint_stage2(pathlib.Path(args.mint_stage2), assert_fixed_point=args.assert_fixed_point,
                             switches=tuple(tuple(s.split("=", 1)) for s in args.mint_switch))
        print(f"MINT stage2 {args.mint_stage2} sha256={digest}" + (" (stage2 == stage3)" if args.assert_fixed_point else ""))
        return 0
    if args.identity_vs:
        return release_identity(args.compiler, extra) if args.identity_vs == "release" else identity_compare(args.identity_vs, args.compiler, extra, self_mode=args.self_mode)
    if args.direct_compile:
        return direct_compile_cli(args.direct_compile, args.compiler, args.out)
    if args.speed_ratio is not None:
        return speed_ratio(args.compiler, speed_programs(args.speed_ratio))
    if args.speed_cycles is not None:
        return speed_cycles(args.compiler, args.speed_cycles, corpus_programs(_REPO / SPEED_LOOPS))
    return string_rows_main(args)


from _selfhost_identity_selftest import _alloc_partition_selftest, _merged_selftest, _partition_compare, release_identity  # noqa: E402  (the plants import this module lazily)
import _frozen_native_oracle  # noqa: E402  (it takes corpus_programs from this module, so the import stands at the end)
