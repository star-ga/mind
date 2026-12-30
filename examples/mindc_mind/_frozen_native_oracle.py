"""References for a native image: the frozen images of the native ELF smoke, checked for integrity, the hash in the trace
note of an image against the reference (check_trace_rows, a part of self_host_native_shadow_scope_smoke), the trace
hashes of the loop forms (check_forms, a part of self_host_native_record_trace_smoke), and the level Off as the
reference of a program that the level full gives back (check_way_back, a part of the shadow scope smoke)."""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import tempfile
import time

from _native_rows import _FULL, _OFF, VALUE_TABLES, WHOLE, exec_run, loop_run, rows_of
from _selfhost_alloc_rows import FULL_LINE, is_full_source
from _selfhost_identity import corpus_programs
from _selfhost_sources import RawCompilerSourceError, self_mode_image
from _stdlib_manifest import seed_blob

_DATA = pathlib.Path(__file__).resolve().parent / "testdata"


def load_manifest(manifest_path: pathlib.Path) -> dict[str, tuple[int, str, str]]:
    """Parse testdata/native_elf_oracle/MANIFEST.txt into
    {name: (size_bytes, sha256_hex, expected_exit_code)}."""
    manifest: dict[str, tuple[int, str, str]] = {}
    for line in manifest_path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, size, sha256_hex, expected_exit = line.split("\t")
        manifest[name] = (int(size), sha256_hex, expected_exit)
    return manifest


def read_oracle(name: str, directory: pathlib.Path, manifest: dict) -> bytes:
    """Return the FROZEN native-ELF oracle reference bytes for fixture `name`
    (testdata/native_elf_oracle/{name}.elf), verified against the recorded
    size/sha256 in MANIFEST.txt so a corrupted or stale frozen reference fails
    LOUD rather than silently poisoning the byte-identity gate."""
    data = (directory / f"{name}.elf").read_bytes()
    recorded = manifest.get(name)
    if recorded is not None:
        exp_size, exp_sha256, _exit = recorded
        got_sha256 = hashlib.sha256(data).hexdigest()
        if len(data) != exp_size or got_sha256 != exp_sha256:
            raise RuntimeError(
                f"frozen oracle {name}.elf integrity check FAILED: "
                f"size {len(data)} (expected {exp_size}), "
                f"sha256 {got_sha256} (expected {exp_sha256})"
            )
    return data


# ===== The mark of the stack =====
# Each image has the header PT_GNU_STACK (read and write, never execute) as its last one. The frozen images and the seeds before
# that header do not have it, and their code is still the reference. So an older image is laid out as the present writer does it:
# the header is added, every later file place moves by 56 bytes, and no byte of the code, the note or the literals changes.
PT_GNU_STACK = 0x6474E551
_STATIC = [(1, 5), (4, 4), (1, 6), (1, 6)]  # type and flags of the headers: code, note, arena, stack; then the literals (1, 4)


def _headers(elf: bytes) -> list[list[int]]:
    phoff, phnum = struct.unpack_from("<Q", elf, 32)[0], struct.unpack_from("<H", elf, 56)[0]
    return [list(struct.unpack_from("<IIQQQQQQ", elf, phoff + 56 * i)) for i in range(phnum)]


def _laid_out(elf: bytes, mark: bool) -> bytes:
    """The static image `elf` with the header of the stack or without it. ValueError for another layout."""
    kept = [h for h in _headers(elf) if h[0] != PT_GNU_STACK]
    if elf[32:40] != struct.pack("<Q", 64) or [(h[0], h[1]) for h in kept] not in (_STATIC, [*_STATIC, (1, 4)]) or kept[0][2] != 0:
        raise ValueError(f"not a static image of the native compiler: headers {[h[:3] for h in kept]}")
    old, new = 64 + 56 * len(_headers(elf)), 64 + 56 * (len(kept) + mark)
    (code, note), by = kept[:2], new - old
    body = elf[old:code[5]] + elf[note[2]:note[2] + note[5]]
    code[5:7] = [code[5] + by, code[6] + by]
    note[2:5] = [place + by for place in note[2:5]]
    if len(kept) == 5:  # the literals stand at the next whole page
        text, at = elf[kept[4][2]:kept[4][2] + kept[4][5]], -(-(new + len(body)) // 4096) * 4096
        body, kept[4][2] = body + bytes(at - new - len(body)) + text, at
    if mark:
        kept.append([PT_GNU_STACK, 6, 0, 0, 0, 0, 0, 16])
    ehdr = bytearray(elf[:64])
    struct.pack_into("<Q", ehdr, 24, struct.unpack_from("<Q", elf, 24)[0] + by)
    struct.pack_into("<H", ehdr, 56, len(kept))
    return bytes(ehdr) + b"".join(struct.pack("<IIQQQQQQ", *h) for h in kept) + body


def _with_mark(elf: bytes, mark: bool) -> bytes:
    kinds = [h[0] for h in _headers(elf)]
    if (PT_GNU_STACK in kinds) == mark or 3 in kinds:  # it is so already, or it has imports (PT_INTERP): that writer always had it
        return elf
    out = _laid_out(elf, mark)
    if _laid_out(out, not mark) != elf:
        raise ValueError("the image holds bytes outside of its headers, code, note and literals")
    return out


def with_gnu_stack(elf: bytes) -> bytes:
    """An older image as the present writer lays it out; a present one unchanged."""
    return _with_mark(elf, True)


def without_gnu_stack(elf: bytes) -> bytes:
    """A present image as the writer before the header laid it out (CODE_ROWS.tsv has the hashes of that layout)."""
    return _with_mark(elf, False) if PT_GNU_STACK in [h[0] for h in _headers(elf)] else elf


def laid_out_now(got: tuple[int, bytes, bytes]) -> tuple[int, bytes, bytes]:
    """(rc, stdout, stderr) of a reference compiler from before the header, its image as the present writer lays it out: the
    candidate that is compared with it must have the header."""
    return (got[0], with_gnu_stack(got[1]), got[2]) if got[1][:4] == b"\x7fELF" else got


def stack_mark_controls() -> list[str]:
    """What is wrong with the two functions above, on the frozen images; [] when nothing is."""
    bad, manifest = [], load_manifest(_DATA / "native_elf_oracle" / "MANIFEST.txt")
    for name in manifest:
        elf = read_oracle(name, _DATA / "native_elf_oracle", manifest)
        now = with_gnu_stack(elf)
        fault = bytearray(now)
        fault[64 + 56 * 5] ^= 1  # the first byte of the code
        if len(now) != len(elf) + 56 or _headers(now)[-1][:2] != [PT_GNU_STACK, 6] or without_gnu_stack(now) != elf:
            bad.append(f"{name}: the header is not there, or the way back is another image")
        if with_gnu_stack(now) != now or without_gnu_stack(bytes(fault)) == elf:
            bad.append(f"{name}: a present image is changed, or a changed code byte is lost")
    return bad if manifest else ["no frozen image"]


# ===== The note of the image =====
# A note of type 1 is the SHA-256 of the mic@3 bytes of the seeded and pruned program, a note of type 2 the SHA-256 of the source. A
# digest that the reference does not give is a false proof, so check_trace_rows builds EVERY program of the repository in the form of a
# user, with the std text in front (the text after the bridge, not the project file): each table (*.tsv) with a program in a cell, each
# .mind file, the request corpus, the generated programs. The seeded reference (ref_notes_of_folder of tests/_ref_mic3_dump.rs) is asked for the
# notes of type 1 only, all in one process: another answer, or none, is red with the name. A note of type 2 must be the hash of its source.
# PROVEN.tsv holds the programs with a proven note by name. The list only grows: a name of it that is not proven now is red.
PROVEN = _DATA / "note_class" / "PROVEN.tsv"
TRACE_CONTROLS = (("control_value", "fn main() -> i64 { return 7; }\n"),
                  ("control_call", "fn f(a: i64, b: i64) -> i64 { return a + b; } fn main() -> i64 { return f(3, 4); }\n"),
                  ("control_full", FULL_LINE.decode() + "\nfn f(a: i64, b: i64) -> i64 { return a + b; } fn main() -> i64 { return f(5, 4); }\n"))
# A comparison as a number behind an `if` that returns, or in a condition: the twin writes other trace bytes than the reference, so the image has to carry the hash of its source.
SOURCE_CONTROLS = (("number_behind_an_if", "fn g(x: i64) -> i64 {\n    if x > 9 { return 1; }\n    return (x > 2) as i64;\n}\nfn main() -> i64 { return g(3); }\n"),
                   ("number_in_a_condition", "fn g(x: i64) -> i64 {\n    if (x > 2) as i64 == 1 { return 7; }\n    return 1;\n}\nfn main() -> i64 { return g(3); }\n"))


def note_of(elf: bytes) -> tuple[int, bytes]:
    """(type, digest) of the PT_NOTE of an image."""
    phoff, phnum = struct.unpack_from("<Q", elf, 32)[0], struct.unpack_from("<H", elf, 56)[0]
    for i in range(phnum):
        kind, _, off = struct.unpack_from("<IIQ", elf, phoff + 56 * i)
        if kind == 4:
            name, desc, ntype = struct.unpack_from("<III", elf, off)
            start = off + 12 + (name + 3 & ~3)
            return ntype, elf[start:start + desc]
    raise ValueError("the image has no PT_NOTE")


def equal_but_note(a: bytes, b: bytes) -> bool:
    """Two images of one source by two entries of the compiler: each byte outside of the evidence note is equal."""
    if len(a) != len(b) or a[:4] != b"\x7fELF":
        return False
    phoff, phnum = struct.unpack_from("<Q", b, 32)[0], struct.unpack_from("<H", b, 56)[0]
    segments = [struct.unpack_from("<IIQQQQ", b, phoff + 56 * i) for i in range(phnum)]
    (at, size), = [(s[2], s[5]) for s in segments if s[0] == 4]
    return a[:at] + a[at + size:] == b[:at] + b[at + size:]


def trace_verdict(note: tuple[int, bytes] | None, source: bytes, want: bytes | None, full: bool = False) -> str:
    """`source` is the text that the compiler read, `want` the digest of the reference, None when it gives none for the text.
    `full`: the note of a program with the line of level full is the SHA-256 of that digest and the line (nb_opt_note.mind)."""
    holds = lambda digest: note[1] == (hashlib.sha256(digest + FULL_LINE).digest() if full else digest)  # noqa: E731
    if note is None:
        return "refused"
    if note[0] == 2:
        return "source_note" if holds(hashlib.sha256(source).digest()) else "OTHER_SOURCE"
    if note[0] != 1 or want is None:
        return "NOT_COMPARED"
    return "equal" if holds(want) else "FALSE"


def trace_programs(root: pathlib.Path, generated) -> dict[str, str]:
    """{program: name} of the repository; a program that is in two tables is in it one time."""
    files = subprocess.run(["git", "-C", str(root), "ls-files", "*.tsv", "*.mind"], capture_output=True, text=True, check=True).stdout.split()
    out: dict[str, str] = {}
    for f in files:
        text = (root / f).read_text(encoding="utf-8", errors="surrogateescape")
        if f.endswith(".mind"):
            out.setdefault(text, f)
            continue
        for ln in text.splitlines():
            cells = ln.split("\t")
            for c in cells[1:] if ln[:1] != "#" else ():
                if "fn main" in c:
                    out.setdefault(c.replace("\\r", "\r").replace("\\n", "\n") + "\n", f"{f}:{cells[0]}")
    for name, src in (*corpus_programs(root / "tests/fixtures/native_lane/request_corpus.txt"), *generated):
        out.setdefault(src, name)
    return out


def trace_image(st, source: bytes, user_lo: int) -> bytes:
    """The image of one program, b"" when the native lane refuses it."""
    image = struct.pack("<qq", user_lo, len(source)) + source
    try:
        r = exec_run([str(st)], image, capture_output=True, timeout=600)
    except RawCompilerSourceError:  # a driver of the compiler
        r = exec_run([str(st)], self_mode_image(image, pathlib.Path(st)), capture_output=True, timeout=600)
    return r.stdout if r.returncode == 0 and r.stdout[:4] == b"\x7fELF" else b""


def seeded_digests(root: pathlib.Path, wd: pathlib.Path, programs: list[bytes], jobs: int) -> list[bytes | None]:
    """The digests of the seeded reference, all programs in one process. A run that ends before each program has its answer raises."""
    from _mindfuzz_twin_emit import _RUST_REF_ENV, _RUST_REF_FEATURES, _RUST_REF_TEST
    with tempfile.TemporaryDirectory(dir=wd) as td:
        for i, src in enumerate(programs):
            pathlib.Path(td, f"{i}.mind").write_bytes(src)
        subprocess.run(["cargo", "test", "--features", _RUST_REF_FEATURES, "--test", _RUST_REF_TEST, "ref_notes_of_folder", "--", "--ignored"],
                       cwd=root, env=dict(_RUST_REF_ENV, MIND_REF_LIST_DIR=td, MIND_REF_LIST_JOBS=str(jobs)), capture_output=True, check=True)
        notes = [pathlib.Path(td, f"{i}.note").read_text() for i in range(len(programs))]
    return [None if n == "none" else bytes.fromhex(n) for n in notes]


def proven_key(name: str, src: bytes) -> str:
    return f"{name}\t{hashlib.sha256(src).hexdigest()[:16]}"


def check_trace_rows(st, wd: pathlib.Path, generated=(), jobs: int = 4) -> int:
    """No image of a program of the repository has a note that is not the hash it says it is."""
    root, blob = _DATA.parents[2], seed_blob()
    names = trace_programs(root, generated)
    names.update({src: name for name, src in TRACE_CONTROLS + SOURCE_CONTROLS})
    programs = [s.encode("utf-8", "surrogateescape") for s in names]

    def one(src: bytes):
        """(source, note). A program that has no note of type 1 alone has none behind the std text: the class reads the text of the
        user, and std only adds names. So these are read alone, and one of eight of them behind the std text."""
        image = trace_image(st, src, 0)
        note = note_of(image) if image else None
        if (note is None or note[0] == 2) and hashlib.sha256(src).digest()[0] % 8:
            return src, note
        image = trace_image(st, blob + src, len(blob))
        return blob + src, note_of(image) if image else None

    t0 = time.monotonic()
    with cf.ThreadPoolExecutor(jobs) as ex:
        read = list(ex.map(one, programs))
    t1 = time.monotonic()
    notes = [n for _, n in read]
    traced = [i for i, n in enumerate(notes) if n and n[0] == 1]
    want = dict(zip(traced, seeded_digests(root, wd, [programs[i] for i in traced], jobs)))
    t2 = time.monotonic()
    full = [is_full_source(s) for s in names]
    got = [trace_verdict(n, source, want.get(i), full[i]) for i, (source, n) in enumerate(read)]
    alone = sum(source[:len(blob)] != blob for source, _ in read)
    count, fails, proven = collections.Counter(got), 0, set()
    for i, (name, v) in enumerate(zip(names.values(), got)):
        if v == "equal":
            proven.add(proven_key(name, programs[i]))
        elif v not in ("source_note", "refused"):
            fails += 1
            print(f"  FAIL  trace {name}: {v}: {programs[i][:300]!r}")
        if (name, programs[i].decode("utf-8", "replace")) in SOURCE_CONTROLS:
            fails += v != "source_note"
            print(f"  {'PASS' if v == 'source_note' else 'FAIL'}  trace {name}: {v}")
        if (name, programs[i].decode("utf-8", "replace")) in TRACE_CONTROLS:
            image = trace_image(st, blob + programs[i], len(blob))
            at = image.rindex(notes[i][1]) if image else 0
            planted = image[:at] + bytes([image[at] ^ 1]) + image[at + 1:] if image else b""
            red = trace_verdict(note_of(planted), blob + programs[i], want.get(i), full[i]) if image else "no image"
            ok = v == "equal" and red == "FALSE" and trace_verdict(notes[i], blob + programs[i], want.get(i), not full[i]) == "FALSE"
            fails += not ok
            print(f"  {'PASS' if ok else 'FAIL'}  trace {name}: {v}, with one bit of the note changed: {red}")
    floor = {ln for ln in PROVEN.read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"}
    for key in sorted(floor - proven):
        fails += 1
        print(f"  FAIL  trace {key}: in {PROVEN.name}, and its note is not proven now")
    for key in sorted(proven - floor):
        print(f"  NEW  {key}")
    print(f"  {'FAIL' if fails else 'PASS'}  trace notes: {len(got)} programs, {len(traced)} compared, {count['equal']} equal ({len(floor)} "
          f"by name), {count['FALSE']} false, {count['NOT_COMPARED']} not comparable, {count['source_note']} with the hash of the source (type 2), "
          f"{count['OTHER_SOURCE']} with another one, {count['refused']} refused; {alone} read alone; images {t1 - t0:.0f} s, reference {t2 - t1:.0f} s")
    return fails


# ===== The form of a loop (run by self_host_native_record_trace_smoke) =====
# The exit of a program does not show the FORM of a lowering: a loop over the name of a constant gives the same value with and
# without the made name of its counter. So the programs of FORM_TABLES are built with their trace note, and the hash in the note is
# compared with the hash of `mindc --emit-mic3`. The programs that are equal stand by name in SAME_TRACE.txt. That list only grows:
# a name of it that is not equal is red, and an equal program that is not in it is red too until it is added.
FORM_TABLES = tuple(t for t in VALUE_TABLES if t.startswith("native_loop_const/"))
_SAME_TRACE = _DATA / "native_loop_const" / "SAME_TRACE.txt"


def _note_holds(elf: bytes, digest: bytes) -> bool:
    """True when the trace note (type 1) of the image holds `digest`."""
    if elf[:4] != b"\x7fELF":
        return False
    table, count = struct.unpack_from("<Q", elf, 32)[0], struct.unpack_from("<H", elf, 56)[0]
    for i in range(count):
        kind, _flags, at = struct.unpack_from("<IIQ", elf, table + 56 * i)
        if kind == 4:  # PT_NOTE
            name, size, note = struct.unpack_from("<III", elf, at)
            start = at + 12 + (name + 3 & ~3)
            return note == 1 and digest in elf[start:start + size]
    return False


def _list_problems(floor: list[str], known: set[str], equal: set[str]) -> list[str]:
    """The list `floor` against the programs that are equal now."""
    out = [f"{n}: twice in the list" for n in sorted({n for n in floor if floor.count(n) > 1})]
    out += [f"{n}: in the list, but no program has this name" for n in sorted(set(floor) - known)]
    out += [f"{n}: the hash in the trace note is not the hash of the reference any more" for n in sorted((set(floor) & known) - equal)]
    return out + [f"{n}: equal to the reference now, add it to {_SAME_TRACE.name}" for n in sorted(equal - set(floor))]


def check_forms(image_of, trace_of) -> None:
    """Each program of FORM_TABLES: the hash in its trace note against the reference; the equal ones are the list. `image_of`
    gives the native image of a source, `trace_of` the bytes of `mindc --emit-mic3` (AssertionError when it has none)."""
    lines = [row for table in FORM_TABLES for row in rows_of(table)]
    programs = {name: src.replace("\\n", "\n").encode() + b"\n" for name, _exit, src in lines}
    floor = [ln for ln in _SAME_TRACE.read_text(encoding="utf-8").splitlines() if ln and ln[0] != "#"]
    images, wanted = {}, {}
    for name, source in programs.items():
        images[name] = image_of(source)
        try:
            wanted[name] = hashlib.sha256(trace_of(source)).digest()
        except AssertionError:  # the reference has no trace for a program that needs a module beside it
            continue
    equal = {name for name, digest in wanted.items() if _note_holds(images[name], digest)}
    # Controls: the hash of another program is not in a note, and a list with a fault is red.
    first = min(equal, default=None)
    if first is None:
        raise AssertionError("forms: no program is equal to the reference")
    if _note_holds(images[first], hashlib.sha256(trace_of(programs[first] + b"fn other_program() -> i64 { return 1; }\n")).digest()):
        raise AssertionError("forms: the control took the hash of another program")
    for fault in (sorted(equal - {first}), [*sorted(equal), "no.such.row"], [*sorted(equal), first]):
        if len(_list_problems(fault, set(programs), equal)) != 1:
            raise AssertionError("forms: a planted fault of the list was not found")
    if len(_list_problems(sorted(equal), set(programs), equal - {first})) != 1:
        raise AssertionError("forms: a planted lost row was not found")
    problems = _list_problems(floor, set(programs), equal)
    for p in problems:
        print(f"  FAIL form {p}")
    if problems:
        raise AssertionError(f"forms: {len(problems)} rows are not as in {_SAME_TRACE.name}")
    print(f"  PASS forms: {len(equal)} of {len(programs)} programs have the trace hash of the reference, as in the list "
          f"({len(programs) - len(wanted)} have no reference)")


# Programs that both levels refuse, with the reason and its place.
_REFUSED = {b"(lane.type.mismatch) in fn `t`": b"""enum C { A, B }
fn t(n: i64) -> C { if n > 5 { return C::B; } return; }
fn main() -> i64 { let r: C = t(3); return match r { C::A => 0, C::B => 5 } + 40; }
""", b"(lane.source.method_call) in fn `b`": b"""fn c(y: i64) -> i64 { if y > 3 { return y * 3; } return y + 1; }
fn a(x: i64) -> i64 { let mut s = c(x); for i in 0..9 { s = s + c(i); } return zz + x; }
fn b(x: i64) -> i64 { let mut s = c(x); for i in 0..9 { s = s + c(i); } return x.foo(3); }
fn main() -> i64 { return a(1) + b(2) + c(2); }
"""}


def way_back_programs() -> dict[str, tuple[str, list[bytes]]]:
    """Large programs -> what the compiler says under the level: no program is refused by the level alone (nb_opt_back.mind).
    Behind a text, one function alone goes back up to about 35,800 lines (45,700 without idle moves in debug)."""

    def text(n, size):
        return "".join(f'const T{i}: String = "{"abcdefgh"[i] * size}";\n' for i in range(n))
    long = "fn f(a: i64, b: i64) -> i64 {\n    let mut s: i64 = a;\n%s    return s;\n}\nfn main() -> i64 {\n    return f(3, 5) & 127;\n}\n"

    def line(i):
        return f"    s = s * {i % 7 + 1} + b - {i % 13};\n" if i % 3 else f"    if s > {1000000 + i} {{\n        s = s - {i};\n    }}\n"

    short = "".join(f"fn h{i}(a: i64) -> i64 {{ let mut s = a; for j in 0..{i % 5 + 2} {{ s = (s * 3 + j) % 1009; }} return s; }}\n" for i in range(1500))
    return {
        "a text behind a small function": ("import std.string;\n" + text(1, 4300000) + "fn at(i: i64) -> i64 { string_get_byte(T0, i) }\n" + long % "    for i in 0..40 {\n        s = s + at(i);\n    }\n", [b"opt.level.off f"]),
        "a text behind a large function": ("import std.string;\n" + text(1, 4300000) + "fn at(i: i64) -> i64 { string_get_byte(T0, i) }\n" + long % ("".join(map(line, range(30000))) + "    for i in 0..40 {\n        s = s + at(i);\n    }\n"), [b"opt.level.off f"]),
        "texts that fill the window": ("import std.string;\n" + text(4, 2097112) + "fn main() -> i64 { let mut s = 0; " + "".join(f"for i in 0..9 {{ s = s + string_get_byte(T{k}, i); }} " for k in range(4)) + "return s % 251; }\n", [WHOLE]),
        "a function of 90,000 lines": (long % "".join(map(line, range(90000))), [WHOLE]),
        "55,000 divisions": (long % "".join(f"    s = s / (b + {i % 50}) + {i};\n" for i in range(55000)), []),
        "60,000 prints": (long % "".join(f'    print("t{i % 9}");\n' for i in range(60000)), []),
        "a function of 20,000 lines": (long % "".join(map(line, range(20000))), []),
        "a sum of 2,000 products": (long % ("    s = " + " + ".join(f"(s * {i + 3} - b)" for i in range(2000)) + ";\n"), []),
        "1,500 functions of one line": (short + "fn main() -> i64 {\n    let mut s = 1;\n" + "".join(f"    s = h{i}(s);\n" for i in range(1500)) + "    return s & 127;\n}\n", []),
    }


def check_way_back(st, wd) -> int:
    """Each program of way_back_programs builds under the level, says what stands there, runs as without the level, and
    takes at most 8 times its compile time: a pass whose time grows with the square of the program took 20 to 40 times."""
    fails = 0
    for name, (src, want) in way_back_programs().items():
        f = wd / f"way_{re.sub('[^a-z0-9]', '_', name)}.mind"
        f.write_text(src, encoding="utf-8")
        at = [time.time()]
        off, full = [(loop_run(st, mark, wd, f), at.append(time.time()))[0] for mark in (_OFF, _FULL)]
        times = [b - a for a, b in zip(at, at[1:])]
        ok = type(off[2]) is list and off[2] == full[2] and full[1] == want and times[1] < 8 * times[0] + 1
        print(f"  {'PASS' if ok else 'FAIL'}  {name}: {str(off[2])[:90]} {str(full[2])[:90]} {full[1]}, {times[0]:.1f} s and {times[1]:.1f} s under the level")
        fails += not ok
    for key, src in _REFUSED.items():
        said = []
        for mark in (_OFF, _FULL):
            text = seed_blob() + mark + src
            r = exec_run([str(st)], struct.pack("<qq", len(seed_blob()), len(text)) + text, capture_output=True, timeout=60)
            said.append((r.returncode, r.stdout, r.stderr))
        ok = said[0] == said[1] and said[0][:2] == (3, b"") and key in said[0][2]
        print(f"  {'PASS' if ok else 'FAIL'}  a refused program has the same reason under the level: {said[1][2][-160:]}")
        fails += not ok
    return fails
