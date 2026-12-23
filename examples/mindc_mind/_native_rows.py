#!/usr/bin/env python3
# Copyright 2026 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Rows of programs with their exit status (testdata/<table>.tsv: name, exit, program), run on the native image.
Holds exec_run too, the start that waits for a busy program file, with its three controls.
A helper of self_host_native_shadow_scope_smoke; check_forms is a part of self_host_native_record_trace_smoke."""
from __future__ import annotations

import errno
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time

from _selfhost_sources import start_child
from _stdlib_manifest import seed_blob

# A fork in a sibling thread holds a copy of the write descriptor of a file that was just written until its child
# execs. An exec of that file in this window fails with ETXTBSY and is retried. Any other OSError, or a writer that
# never lets go, still fails the caller. Same rule as exec_run of _cf_harness.py.
ETXTBSY_TRIES, ETXTBSY_WAIT = 250, 0.02  # up to 5 s for a writer to let go
_retries = [0]


def exec_run(argv, payload=None, **kw):
    """start_child (stdin = `payload`), retried while the target is busy (ETXTBSY) and only then."""
    for _ in range(ETXTBSY_TRIES - 1):
        try:
            return start_child(argv, payload, **kw)
        except OSError as e:
            if e.errno != errno.ETXTBSY:
                raise
            _retries[0] += 1
            time.sleep(ETXTBSY_WAIT)
    return start_child(argv, payload, **kw)


def _hold(path: pathlib.Path):
    """A child that keeps `path` open for writing until its stdin closes."""
    p = subprocess.Popen([sys.executable, "-c", "import sys; f = open(sys.argv[1], 'r+b'); "
                          "print('held', flush=True); sys.stdin.read()", str(path)],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    return p, p.stdout.readline().strip() == b"held"


def _let_go(p) -> None:
    p.stdin.close()
    p.wait()
    p.stdout.close()


def _try(path: pathlib.Path):
    """Exit status of `path` through exec_run, or the errno of the OSError it raised."""
    try:
        return exec_run([str(path)], capture_output=True, timeout=60).returncode
    except OSError as e:
        return ("OSError", e.errno)


def check_exec_retry(wd: pathlib.Path) -> int:
    """Controls for exec_run. Prints one verdict line each; returns the number failed.
    They change ETXTBSY_TRIES for a moment, so call them before any thread pool starts.

    1. A file that a writer holds runs once the writer lets go, and at least one
       retry is counted. The writer lets go only after the first retry is counted
       (or after 3 s when none comes), so the busy exec is certain and no sleep
       length decides the verdict.
    2. A writer that never lets go fails: with 3 tries the exec raises ETXTBSY after
       exactly 2 retries. The writer is let go after 3 s at the latest, so a retry
       without a bound shows as a run, not as a hang.
    3. An error other than ETXTBSY is raised at once, with no retry."""
    global ETXTBSY_TRIES
    h = wd / "held.sh"
    h.write_text("#!/bin/sh\nexit 7\n")
    h.chmod(0o755)

    holder, held = _hold(h)
    before = _retries[0]

    def release():
        deadline = time.monotonic() + 3.0
        while _retries[0] == before and time.monotonic() < deadline:
            time.sleep(0.005)
        holder.stdin.close()

    rel = threading.Thread(target=release)
    rel.start()
    got = _try(h)
    rel.join()
    _let_go(holder)
    retried = _retries[0] - before
    ok_busy = held and got == 7 and retried >= 1
    print(f"  {'PASS' if ok_busy else 'FAIL'}  harness: exec while another process holds a write descriptor "
          f"(released at the first retry): got={got} want=7 retries={retried}")

    holder, held = _hold(h)
    before, keep = _retries[0], ETXTBSY_TRIES
    late = threading.Timer(3.0, holder.stdin.close)
    late.start()
    ETXTBSY_TRIES = 3
    try:
        stuck = _try(h)
    finally:
        ETXTBSY_TRIES = keep
        late.cancel()
        late.join()
        _let_go(holder)
    retried = _retries[0] - before
    ok_stuck = held and stuck == ("OSError", errno.ETXTBSY) and retried == 2
    print(f"  {'PASS' if ok_stuck else 'FAIL'}  harness: a writer that never lets go fails after the last try: "
          f"got={stuck} want=('OSError', {errno.ETXTBSY}) retries={retried} want=2")

    before = _retries[0]
    other = _try(wd / "absent.bin")
    ok_other = other == ("OSError", errno.ENOENT) and _retries[0] == before
    print(f"  {'PASS' if ok_other else 'FAIL'}  harness: an error other than ETXTBSY is raised at once: "
          f"got={other} want=('OSError', {errno.ENOENT}) retries={_retries[0] - before}")
    return (not ok_busy) + (not ok_stuck) + (not ok_other)


_DATA = pathlib.Path(__file__).resolve().parent / "testdata"
# table -> the least count of rows: names declared again with the other type (i64, f64) in every kind of block; the
# integer type of a value (width and sign) in every form; the
# scrutinee of a match, which runs one time; the cast of a u64 to f64; programs that need
# two of these at once; `/` and `%` at every signed width, native only, and of numbers that the parser makes;
# a constant whose name a loop, a let, a match arm or a parameter takes;
# the operand of a unary `-` or `!`;
# the end of an `if` or `match` that starts a statement;
# std fns that a program does not name, replaces, or finds in one slot of the table of names;
# the words of a `let` at their places;
# the count of an array type and of its literal;
# a line end inside of a statement;
# an f64 and an integer in a place of the other type;
# guards that no other row reaches;
# programs that the file ends in;
# numbers with and without a prefix.
VALUE_TABLES = {"native_names/ROWS": 260, "native_names/WIDTHS": 166, "native_names/TYPES": 311,
                "native_match_head/ROWS": 106, "native_u64_f64/ROWS": 30, "native_crossed/ROWS": 61, "native_div/ROWS": 226, "native_div/NARROW": 204, "native_div/PLACE": 128,
                "native_loop_const/ROWS": 168, "native_loop_const/MODULES": 124, "native_loop_const/PAIRS": 130, "native_loop_const/LET": 30,
                "native_unary/ROWS": 58, "native_form_end/ROWS": 61, "native_std_trim/ROWS": 10,
                "native_let_head/ROWS": 24, "native_array_count/ROWS": 22, "native_line_end/ROWS": 56, "native_type_store/ROWS": 54, "native_guards/ROWS": 6,
                "native_unfinished/ROWS": 79, "native_numbers/ROWS": 271}


def rows_of(table: str) -> list[list[str]]:
    text = (_DATA / f"{table}.tsv").read_text(encoding="utf-8")
    return [ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#")]


def native_exit(stage1: pathlib.Path, src: str, wd: pathlib.Path, name: str, std: bool = True, key: bool = False):
    """('ok', exit) | ('refused', rc) | ('crash', detail). std=False: no std modules in front of the program.
    key=True: a refusal gives the lane key of the report, or "" when it has none, in the place of rc."""
    blob = seed_blob() if std else b""
    combined = blob + src.encode()
    img = struct.pack("<qq", len(blob), len(combined)) + combined
    r = exec_run([str(stage1)], img, capture_output=True, timeout=600)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        if r.returncode < 0:
            return "crash", f"stage1 signal {r.returncode}"
        named = re.search(rb"lane\.[a-z0-9_.]*[a-z0-9]", r.stderr) if key else None
        return "refused", (named[0].decode() if named else "") if key else r.returncode
    p = wd / f"{name}.nat"
    p.write_bytes(r.stdout)
    os.chmod(p, 0o755)
    try:
        e = exec_run([str(p)], capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return "crash", "elf did not exit within 60 s (hang)"
    if e.returncode < 0:
        return "crash", f"elf signal {e.returncode}"
    return "ok", e.returncode


def value_row(st, wd, src: str) -> str:
    """The exit of the program as text, or REFUSED and the lane key of the report. The std modules go in front only when
    it does not build without them."""
    src = src.replace("\\n", "\n") + "\n"
    kind, value = native_exit(st, src, wd, "value_row", std=False)
    if kind == "refused":
        kind, value = native_exit(st, src, wd, "value_row", key=True)
    if kind == "refused":
        return f"REFUSED:{value}" if value else "REFUSED"
    return str(value) if kind == "ok" else f"{kind} {value}"


def row_right(want: str, got: str) -> bool:
    """REFUSED takes a refusal with each key or none; REFUSED:lane.x takes this key only."""
    return got == want or (want == "REFUSED" and got.startswith("REFUSED:"))


def long_rows() -> list[list[str]]:
    """4,100 names between a value or a target and its store: the scan of the names has no limit, so the type is found."""
    head, tail = "struct P { x: i64 } fn main() -> i64 { ", "p.x = z; return 7; }"
    z, p, names = "let z: i64 = 7; ", "let mut p: P = P { x: 1 }; ", "".join(f"let a{i}: i64 = 1; " for i in range(4100))
    return [["long_value", "7", head + z + names + p + tail], ["long_target", "7", head + p + names + z + tail]]


def name_rows() -> list[list[str]]:
    """The limit of 16,384 local names between a read and the declaration of its name (nb_name_reach.mind). n = the names in
    scope at the read of `a`, itself included; the last four read no name that is too far away."""
    many = lambda n, x="x": f"let {x}0: i64 = 1; " + "".join(f"let {x}{i}: i64 = {x}{i - 1} + 1; " for i in range(1, n))  # noqa: E731
    fn, end, far = "fn f(a: i64) -> i64 { ", " } fn main() -> i64 { return f(7); }", "REFUSED:lane.source.local_names"
    rows = [[f"reach.param.{n}", want, fn + many(n - 1) + "return a;" + end] for n, want in ((16383, "7"), (16384, "7"), (16385, far))]
    rows += [[f"reach.let.{n}", want, "fn f(b: i64) -> i64 { let a: i64 = b; " + many(n - 1) + "return a;" + end]
             for n, want in ((16384, "7"), (16385, far))]
    rows += [[f"reach.for.{n}", want, fn + "let mut t: i64 = 0; " + many(n - 3) + "for i in 0..1 { t = a + i; } return t;" + end]
             for n, want in ((16384, "7"), (16385, far))]
    block, two = f"if a > 0 {{ {many(9000)} }} ", many(9000) + "return a; } "
    return rows + [["reach.blocks", "7", fn + block + block + "return a;" + end],
                   ["reach.two_fns", "7", "fn g(a: i64) -> i64 { " + two + fn + two + end[3:]],
                   ["reach.write", "7", fn + "let mut t: i64 = 0; " + many(17000) + "t = 7; return 7;" + end],
                   ["reach.chain", "7", fn + many(20000) + "return x19999 - 19993;" + end]]


def check_value_rows(st, wd) -> int:
    """Every program of VALUE_TABLES ends with the exit of its row; a refusal is a failure too, unless its row says REFUSED (row_right)."""
    fails = 0
    for table, least in VALUE_TABLES.items():
        rows = rows_of(table) + (long_rows() + name_rows() if table == "native_names/TYPES" else [])
        bad = [(name, want, got) for name, want, src in rows if not row_right(want, got := value_row(st, wd, src))]
        fails += len(bad) + (len(rows) < least)
        for name, want, got in bad:
            print(f"  FAIL  {table} {name}: {got} for {want}")
        print(f"  {'FAIL' if bad or len(rows) < least else 'PASS'}  {table}: {len(rows) - len(bad)} of {len(rows)} right")
    return fails


def check_paren_rows(st, wd):
    """testdata/native_parens/ROWS.tsv: each program has the status of its row, and a redundant parenthesis
    changes no byte in front of the evidence note (whose hash follows the reference, which tells `-(5)` from `-5`)."""
    rows = rows_of("native_parens/ROWS")
    bad = 0
    for k, want, src, bare in rows:
        got = native_exit(st, src.replace("\\n", "\n") + "\n", wd, f"pr_{k}", std=False)
        ok = got[0] == "refused" if want == "REFUSED" else got == ("ok", int(want))
        if ok and bare != "-":
            twin = native_exit(st, bare.replace("\\n", "\n") + "\n", wd, f"pb_{k}", std=False)
            ok = twin == got and code_bytes(wd / f"pr_{k}.nat") == code_bytes(wd / f"pb_{k}.nat")
            got = got + ("" if ok else f"without parentheses: {twin}",)
        bad += not ok
        if not ok:
            print(f"  FAIL  paren row {k}: native={got} want={want}")
    print(f"  {'FAIL' if bad or len(rows) < 160 else 'PASS'}  paren rows: {len(rows) - bad} of {len(rows)} right")
    return bad + (len(rows) < 160)


def code_bytes(elf: pathlib.Path) -> bytes:
    """The image up to its PT_NOTE segment."""
    o = elf.read_bytes()
    phoff, phnum = struct.unpack_from("<Q", o, 32)[0], struct.unpack_from("<H", o, 56)[0]
    notes = [struct.unpack_from("<Q", o, phoff + 56 * i + 8)[0] for i in range(phnum)
             if struct.unpack_from("<I", o, phoff + 56 * i)[0] == 4]
    return o[:min(notes)]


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
