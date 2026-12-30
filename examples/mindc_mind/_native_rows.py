#!/usr/bin/env python3
# Copyright 2026 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Rows of programs with their exit status (testdata/<table>.tsv: name, exit, program), run on the native image.
Holds exec_run too, the start that waits for a busy program file, with its three controls.
A helper of self_host_native_shadow_scope_smoke and self_host_native_fp_smoke."""
from __future__ import annotations

import concurrent.futures as cf
import errno
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time

from _selfhost_sources import compiler_library, self_mode_image, start_child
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
_FULL = b"// mind: native_opt = full\n"
_OFF = b"//".ljust(len(_FULL) - 1) + b"\n"  # as long as _FULL: a failed assert names bytes of the source
# table -> the least count of rows: names declared again with the other type (i64, f64) in every kind of block; the integer type of a value (width and sign) in every form; the scrutinee of a
# match, which runs one time, and the type of its value inside of an expression; the cast of a u64 to f64 and of an f64 to a narrow integer; programs that need two of these at once; `/` and
# `%` at every signed width, native only, and of numbers that the parser makes; a constant whose name a loop, a let, a match arm or a parameter takes; the operand of a unary `-` or `!`; the
# end of an `if` or `match` that starts a statement; std fns that a program does not name, has a name of, or finds in one slot of the table of names; the words of a `let` at their places; the
# count of an array type and of its literal; a line end inside of a statement; an f64 and an integer in a place of the other type; guards that no other row reaches; the range rule of the
# standard library; programs that the file ends in; numbers with and without a prefix, and a number with a slot, an element or a call behind it; a `continue`, `break` or `return` inside of a
# value, in each place of a value; the order of an index, a store, a record literal and the head of a match; the payload name of an enum, a call of a value, a loop exit with no loop round it,
# a loop in the place of a value, and a file that is cut; an i64 constant with an expression as its value, and a constant list; a tuple `let`; a `let` inside a range `for` over an outer name
# or over the counter; system calls in the place of the C functions that std declares; a `return` with no value; an array of a `let` in the frame of its function, and one that something keeps.
VALUE_TABLES = {"native_names/ROWS": 365, "native_names/WIDTHS": 166, "native_names/TYPES": 298,
                "native_match_head/ROWS": 122, "native_match_head/WIDTHS": 349, "native_u64_f64/ROWS": 30, "native_f64_narrow/ROWS": 108, "native_const_list/ROWS": 48, "native_let_tuple/ROWS": 34, "native_crossed/ROWS": 61, "native_div/ROWS": 226, "native_div/NARROW": 204, "native_div/PLACE": 128,
                "native_loop_const/ROWS": 216, "native_loop_const/MODULES": 124, "native_loop_const/PAIRS": 130, "native_loop_const/LET": 30,
                "native_unary/ROWS": 58, "native_form_end/ROWS": 61, "native_std_trim/ROWS": 19,
                "native_let_head/ROWS": 24, "native_array_count/ROWS": 22, "native_line_end/ROWS": 79, "native_type_store/ROWS": 54, "native_guards/ROWS": 6, "native_std_range/ROWS": 54,
                "native_unfinished/ROWS": 79, "native_numbers/ROWS": 339, "native_numbers/PARTS": 91,
                "native_forms/EXITS": 234, "native_forms/ORDER": 59, "native_forms/NAMES": 194,
                "native_const_expr/ROWS": 77, "native_for_scope/ROWS": 10, "native_sys_rows/ROWS": 23, "native_return/ROWS": 31, "native_frame_array/ROWS": 49, "native_index_nested/ROWS": 500}
# The parts that hold MIND text in words -> the prefix of their functions.
_LIST_TEXT = {pathlib.Path(__file__).with_name("nb_list_text.mind"): "nbgl", pathlib.Path(__file__).with_name("nb_sum_text.mind"): "nbsm"}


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
        if r.returncode < 0 or r.returncode == 77:  # 77: the compiler itself asked outside of a range, which is no refusal
            return "crash", f"stage1 status {r.returncode}"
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
    """REFUSED takes a refusal with each key or none; REFUSED:lane.x takes this key only, and REFUSED: a refusal with no key."""
    return got == want or (want == "REFUSED" and got.startswith("REFUSED:")) or (want == "REFUSED:" and got == "REFUSED")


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


def list_text(source: str, fn: str) -> str:
    """nb_list_text.mind or nb_sum_text.mind with the words of its `//|` lines: 8 bytes in each word, the first lowest, 48 words in a function."""
    text = "".join(line[4:] + "\n" for line in source.split("\n") if line.startswith("//| "))
    # The last line ends the list text as nb_list_tok.mind reads it.
    if len(text) % 8 or (fn == "nbgl" and not text.endswith("// 0 = __mind_list_len( __mind_list_get(\n")):
        raise ValueError(f"the text of {fn} has {len(text)} bytes, no whole number of words, or another last line")
    words = [struct.unpack("<q", text[i:i + 8].encode())[0] for i in range(0, len(text), 8)]
    out = f"\n// The length of the text in bytes.\npub fn {fn}_text_len() -> i64 {{\n    {len(text)}\n}}\n"
    names = [f"{fn}_text_{i}" for i in range((len(words) + 47) // 48)]
    for i, name in enumerate(names):
        rows = "".join(f"    __mind_store_i64(p + {(48 * i + k) * 8}, {w});\n" for k, w in enumerate(words[48 * i:48 * i + 48]))
        out += f"\npub fn {name}(p: i64) -> i64 {{\n{rows}    0\n}}\n"
    calls = "".join(f"    let _{chr(97 + i)}: i64 = {name}(p);\n" for i, name in enumerate(names))
    head = source[:source.index("\n// The length of the text in bytes.")]
    return head + out + f"\n// Write the text at p.\npub fn {fn}_text_put(p: i64) -> i64 {{\n{calls}    0\n}}\n"


def check_list_text() -> int:
    bad = [path.name for path, fn in _LIST_TEXT.items() if list_text(source := path.read_text(encoding="utf-8"), fn) != source]
    print(f"  {'FAIL' if bad else 'PASS'}  the words of nb_list_text.mind and nb_sum_text.mind are their text {bad or ''}")
    return len(bad)


def check_value_rows(st, wd) -> int:
    """Every program of VALUE_TABLES ends with the exit of its row; a refusal is a failure too, unless its row says REFUSED (row_right)."""
    fails = check_list_text()
    for table, least in VALUE_TABLES.items():
        rows = rows_of(table) + (long_rows() + name_rows() if table == "native_names/TYPES" else [])
        bad = [(name, want, got) for name, want, src in rows if not row_right(want, got := value_row(st, wd, src))]
        fails += len(bad) + (len(rows) < least)
        for name, want, got in bad:
            print(f"  FAIL  {table} {name}: {got} for {want}")
        print(f"  {'FAIL' if bad or len(rows) < least else 'PASS'}  {table}: {len(rows) - len(bad)} of {len(rows)} right")
    return fails


# The compiler of BLOCK.tsv: `frame_bl(N)` in a source is the node of a block of N bytes, made by the builder itself.
_BLOCK_CALL = ("pub fn nbfb_slots(buf: i64, call: i64) -> i64 {\n    let callee: i64 = ast_child0(call);\n    let lo: i64 = ast_span_lo(callee);\n", """
    if ast_span_hi(callee) - lo == 8 {
        if __mind_load_i64(buf + lo) == 7809909593045299814 {
            let count: i64 = __mind_load_i64(ast_child1(call));
            let own: i64 = nbfb_node(buf, lo, parse_int_span(buf, ast_span_lo(count), ast_span_hi(count), 0));
            if own == 0 {
                return 0;
            }
            return nbfb_slots(buf, own);
        }
    }
""")
# name -> (text, planted text, rows that have to turn red)
BLOCK_FAULTS = {"distance": ("nb_slot_disp(first + n - 1)", "nb_slot_disp(first + n - 2)", {"side.by.side", "ssa.most"}),
                "page touch": ("    if frame < nbfr_page() {\n", "    if frame > 0 {\n", {"deep.stop"})}


def block_compiler(wd: pathlib.Path, name: str, *changes, driver: tuple = ("selfhost_driver.mind",)) -> pathlib.Path:
    """A compiler that the committed seed makes from this tree with `changes`, each a text that stands one time and its new text; `driver`: the files with its main."""
    text = compiler_library().decode()
    for old, new in changes:
        if text.count(old) != 1:
            raise ValueError(f"{name}: a planted text stands {text.count(old)} times")
        text = text.replace(old, new)
    blob, here = seed_blob(), pathlib.Path(__file__).resolve().parent
    source = blob + text.encode() + b"\n" + b"".join((here / part).read_bytes() for part in driver)
    seed = here / "testdata/selfhost_loop/stage1.elf"
    image = self_mode_image(struct.pack("<qq", len(blob), len(source)) + source, seed)
    r = start_child([str(seed)], image, capture_output=True, timeout=1200)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        raise RuntimeError(f"{name}: the seed made no compiler: {r.returncode} {r.stderr[-300:]!r}")
    out = wd / f"block_{name.replace(' ', '_')}.elf"
    out.write_bytes(r.stdout)
    out.chmod(0o755)
    return out


def check_frame_block(wd) -> int:
    """native_frame_array/BLOCK.tsv: each row has its status, and each compiler of BLOCK_FAULTS turns its rows red."""
    spell = (_BLOCK_CALL[0], _BLOCK_CALL[0] + _BLOCK_CALL[1].lstrip("\n"))
    rows = rows_of("native_frame_array/BLOCK")
    wrong = lambda st: {name for name, want, src in rows if not row_right(want, value_row(st, wd, src))}  # noqa: E731
    bad = wrong(block_compiler(wd, "right", spell))
    print(f"  {'FAIL' if bad or len(rows) < 15 else 'PASS'}  native_frame_array/BLOCK: {len(rows) - len(bad)} of {len(rows)} right {sorted(bad)}")
    fails = len(bad) + (len(rows) < 15)
    for name, (old, new, red) in BLOCK_FAULTS.items():
        got = wrong(block_compiler(wd, name, spell, (old, new)))
        print(f"  {'PASS' if red <= got else 'FAIL'}  planted fault `{name}`: red {sorted(got)}")
        fails += not red <= got
    return fails


# The rules for loops: testdata/<folder>/*.mind -> the least count of programs. A program yes_* has another image without the rule of its folder, each other one the same, and refused_* has none. A first line `// args: ..` names the runs. The programs of LOOP_OTHER only have to give equal output: numbers in an address, an assert in
# a callee, and a table that pays in a test build only.
LOOP_FOLDERS, LOOP_OTHER = {"native_row_test": 58, "native_loop_fill": 42, "native_loop_keep": 48, "native_loop_ahead": 63, "native_masked_copy": 107, "native_loop_turn": 16, "native_print": 8, "native_stop": 4, "native_cols_once": 19}, ("yes_offset_", "yes_one_base", "call_assert", "no_light")
# The first bytes of a block that reads a table (nb_table_bytes.mind, nb_masked_copy_bytes.mind), and the programs that have it: no other one has.
WHOLE, LOOP_BLOCKS = b"opt.level.off the whole program", {"f20f2cc0f20f58c1418b0483": ("native_loop_ahead/yes_blocks_", "native_masked_copy/yes_beside_fill"), "56574983bb20010000007421660fefc0": ("native_masked_copy/yes_",)}


def loop_run(who, mark: bytes, wd: pathlib.Path, f: pathlib.Path):  # -> the image of program f, what the compiler says about functions that a check refused, and status, output and errors of each run, or "no image", or "time-out"
    text, first = seed_blob() + mark + f.read_bytes(), f.read_bytes().split(b"\n", 1)[0].decode()
    r = exec_run([str(who)], struct.pack("<qq", len(seed_blob()), len(text)) + text, capture_output=True, timeout=600)
    said = sorted(set(re.findall(rb"opt\.(?:home\.image|print\.call|stop\.call|level\.off|dropped [a-z]+|refused (?:frame|call))[^\n]*", r.stderr)))
    image = r.stdout if r.returncode == 0 and r.stdout[:4] == b"\x7fELF" else b""
    p = wd / f"{pathlib.Path(who).stem}_{f.stem}_{mark == _FULL}.nat"
    p.write_bytes(image)
    p.chmod(0o755)  # wd is a temporary folder of the caller
    try:
        return image, said, not image and "no image" or [(e.returncode, e.stdout, e.stderr) for e in (exec_run([str(p), a], capture_output=True, timeout=60) for a in (first[9:].split() if first.startswith("// args: ") else "0"))]
    except subprocess.TimeoutExpired:
        return image, said, "time-out"


def loop_right(st, off, wd: pathlib.Path, f: pathlib.Path) -> bool:
    """Equal output and status with and without the rules, and the rule stands in the image when the name says so. A pass that a check refused is red: a step that the clean compiler drops is lost, though the output is right."""
    all_three = [loop_run(who, mark, wd, f) for who, mark in ((st, _OFF), (st, _FULL), (off, _FULL))]
    images = [b"" if said else image for image, said, _ in all_three]
    if f.name.startswith("refused_") or not all(images):
        return f.name.startswith("refused_") and not any(images)
    return all_three[0][2] == all_three[1][2] != "time-out" and all((bytes.fromhex(b) in images[1]) == f"{f.parent.name}/{f.name}".startswith(names) for b, names in LOOP_BLOCKS.items()) and (f.name.startswith(LOOP_OTHER) or (images[1] != images[2]) == f.name.startswith("yes_"))


def proof_right(clean, st, blind, wd: pathlib.Path, f: pathlib.Path, fn: str) -> str:
    """A fault in the final code: the proof alone gives fn back (fn `turn`: the check of the turned loop alone, each loop with the fault; `call`: the check of a place that prints or stops; `refused`: the one of its distance or its row, and the whole program goes back to the level Off: right, or refused there too when the fault stands at both levels; `kept`: a count, and all blocks stay) and that image is right. The answer is the other status or output that the fault gives without the proof (blind), or ""."""
    want, (_, said, back), free = loop_run(clean, _OFF, wd, f)[2], loop_run(st, _FULL, wd, f), loop_run(blind, _FULL, wd, f)[2]
    same, keys = want if fn != "refused" else loop_run(st, _OFF, wd, f)[2], {"turn": [b"opt.dropped turn"], "call": [b"opt.dropped call"], "kept": [b"opt.dropped call"], "refused": [b"opt.print.call", b"opt.stop.call", b"opt.refused call"]}.get(fn, [f"opt.dropped home {fn}".encode()])
    said = said if fn != "refused" else [s for s in said if s != WHOLE and not s.startswith(b"opt.dropped ")] if (WHOLE in said) == (back != "no image") else [b"no way back"]  # the level alone refuses nothing, and a program that comes back is told; that a check in front of it said no too is no matter
    alone = {next((k for k in keys if s == k or s.startswith(k + b" ")), s) for s in said} in [{k} for k in keys] and type(want) is type(free) is list and back == same and same in (want, "no image")
    if fn == "kept":
        return "right, with the word" if alone else ""
    return "; ".join(f"status {b[0]} for {a[0]}" if a[0] != b[0] else "other output" for a, b in zip(want, free) if alone and a != b)


# The folders in shares of about equal work, each folder in one share. A share makes the compilers that its folders need: the ones for all folders (`on`, `1`, `2`) stand in more than one.
LOOP_SHARES = (("native_row_test", "native_loop_turn", "native_cols_once"), ("native_loop_fill", "native_loop_ahead", "native_masked_copy"), ("native_loop_keep", "native_print", "native_stop"))


def loop_share(shard: str) -> tuple:
    """The folders of share K/N of LOOP_SHARES; 1/1 is all of them. ValueError for another share, or when a folder is not in exactly one."""
    k, n = map(int, shard.split("/"))
    shares = (tuple(LOOP_FOLDERS),) if n == 1 else LOOP_SHARES
    if n != len(shares) or not 1 <= k <= n or sorted(f for s in shares for f in s) != sorted(LOOP_FOLDERS):
        raise ValueError(f"no share {shard} of the loop folders: {len(LOOP_SHARES)} shares, each folder in one")
    return shares[k - 1]


def check_loops(wd, shard: str = "1/1", jobs: int = 4) -> int:
    """Each program of LOOP_FOLDERS is right, each planted fault of testdata/LOOPS.tsv turns its programs red, and the proof alone sees each fault in the final code. `shard`: loop_share."""
    folders, fails, plants, made = loop_share(shard), 0, [[c.replace("\\n", "\n") for c in row] for row in rows_of("LOOPS")], {}
    faults, proofs = ({r[1] for r in plants} - {"all", "off", "blind", *w} for w in ((), ("1", "2")))
    for folder, who, old, new, _ in plants:
        for name in {"all": ["on", *faults, *(f"{w} blind" for w in proofs), *(f"{d} off" for d in LOOP_FOLDERS)], "off": [f"{folder} off"], "blind": [f"{w} blind" for w in proofs if any(r[:2] == [folder, w] for r in plants)]}.get(who, [who, f"{who} blind"] if who in proofs else [who]):
            made.setdefault(name, []).append((old, new))
    used = {r[1] for r in plants if r[0] in folders}
    made = {who: c for who, c in made.items() if who == "on" or who.removesuffix(" off") in folders or who.removesuffix(" blind") in used}
    with cf.ThreadPoolExecutor(jobs) as pool:
        made = {who: pool.submit(block_compiler, wd, f"loops {who}", *changes) for who, changes in made.items()}
        for folder, least in ((f, LOOP_FOLDERS[f]) for f in folders):
            files, off = sorted((_DATA / folder).glob("*.mind")), made[f"{folder} off"].result()
            for who in ["on", *dict.fromkeys(r[1] for r in plants if r[0] == folder and r[1] in faults)]:
                red = [n for r in plants if r[:2] == [folder, who] for n in r[4].split()]
                if who in proofs:
                    got = {n: proof_right(made["on"].result(), made[who].result(), made[f"{who} blind"].result(), wd, _DATA / folder / f"{n.split(':')[0]}.mind", n.split(":")[1]) for n in red}
                else:
                    got = {f.stem for f, right in zip(files, pool.map(loop_right, *zip(*((made[who].result(), off, wd, f) for f in files)))) if not right}
                ok = not got and len(files) >= least if who == "on" else bool(red) and set(red) <= {n for n in got if who not in proofs or got[n]}
                print(f"  {'PASS' if ok else 'FAIL'}  {folder}: {f'{len(files)} programs, {least} or more' if who == 'on' else f'planted fault {who}'}, {f'red by the proof alone, without it: {got}' if who in proofs else f'red {sorted(got)}'}")
                fails += not ok
    return fails


def check_paren_rows(st, wd):
    """testdata/native_parens/ROWS.tsv: each program has the status of its row, and a redundant parenthesis
    changes no byte in front of the evidence note (whose hash follows the reference, which tells `-(5)` from `-5`)."""
    rows = rows_of("native_parens/ROWS")
    bad = 0
    for k, want, src, bare, *other in rows:
        got = native_exit(st, src.replace("\\n", "\n") + "\n", wd, f"pr_{k}", std=False)
        ok = got[0] == "refused" if want == "REFUSED" else got == ("ok", int(want))
        if ok and bare != "-":
            twin = native_exit(st, bare.replace("\\n", "\n") + "\n", wd, f"pb_{k}", std=False)
            same = twin == got and code_bytes(wd / f"pr_{k}.nat") == code_bytes(wd / f"pb_{k}.nat")
            ok = twin == got and same != (other == ["other code"])
            got = got + ("" if ok else f"without parentheses: {twin}, {'equal' if same else 'other'} code",)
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


if __name__ == "__main__" and sys.argv[1:] == ["--write-list-text"]:
    for _path, _fn in _LIST_TEXT.items():
        _path.write_text(list_text(_path.read_text(encoding="utf-8"), _fn), encoding="utf-8")
