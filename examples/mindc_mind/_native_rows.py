#!/usr/bin/env python3
# Copyright 2026 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Rows of programs with their exit status (testdata/<table>.tsv: name, exit, program), run on the native image.
A helper of self_host_native_shadow_scope_smoke."""
from __future__ import annotations

import os
import pathlib
import struct
import subprocess

from _exec_retry import exec_run
from _stdlib_manifest import seed_blob

_DATA = pathlib.Path(__file__).resolve().parent / "testdata"
# table -> the least count of rows: names declared again with the other type (i64, f64) in every kind of block; the
# integer type of a value (width and sign) in every form; the
# scrutinee of a match, which runs one time; the cast of a u64 to f64; programs that need
# two of these at once; `/` and `%` at every signed width, native only;
# a constant whose name a loop, a let, a match arm or a parameter takes;
# the operand of a unary `-` or `!`;
# the end of an `if` or `match` that starts a statement;
# std fns that a program does not name, replaces, or finds in one slot of the table of names.
VALUE_TABLES = {"native_names/ROWS": 426, "native_names/TYPES": 276, "native_match_head/ROWS": 22, "native_u64_f64/ROWS": 30,
                "native_crossed/ROWS": 59, "native_div/ROWS": 400,
                "native_loop_const/ROWS": 422, "native_unary/ROWS": 58, "native_form_end/ROWS": 56,
                "native_std_trim/ROWS": 10}


def rows_of(table: str) -> list[list[str]]:
    text = (_DATA / f"{table}.tsv").read_text(encoding="utf-8")
    return [ln.split("\t") for ln in text.splitlines() if ln and not ln.startswith("#")]


def native_exit(stage1: pathlib.Path, src: str, wd: pathlib.Path, name: str, std: bool = True):
    """('ok', exit) | ('refused', rc) | ('crash', detail). std=False: no std modules in front of the program."""
    blob = seed_blob() if std else b""
    combined = blob + src.encode()
    img = struct.pack("<qq", len(blob), len(combined)) + combined
    r = exec_run([str(stage1)], img, capture_output=True, timeout=600)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        if r.returncode < 0:
            return "crash", f"stage1 signal {r.returncode}"
        return "refused", r.returncode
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
    """The exit of the program as text. The std modules go in front only when it does not build without them."""
    src = src.replace("\\n", "\n") + "\n"
    kind, value = native_exit(st, src, wd, "value_row", std=False)
    if kind == "refused":
        kind, value = native_exit(st, src, wd, "value_row")
    if kind == "refused":
        return "REFUSED"
    return str(value) if kind == "ok" else f"{kind} {value}"


def long_rows() -> list[list[str]]:
    """4,100 names between a value or a target and its store: the scan of the names has no limit, so the type is found."""
    head, tail = "struct P { x: i64 } fn main() -> i64 { ", "p.x = z; return 7; }"
    z, p, names = "let z: i64 = 7; ", "let mut p: P = P { x: 1 }; ", "".join(f"let a{i}: i64 = 1; " for i in range(4100))
    return [["long_value", "7", head + z + names + p + tail], ["long_target", "7", head + p + names + z + tail]]


def check_value_rows(st, wd) -> int:
    """Every program of VALUE_TABLES ends with the exit of its row; a refusal is a failure too, unless its row says REFUSED."""
    fails = 0
    for table, least in VALUE_TABLES.items():
        rows = rows_of(table) + (long_rows() if table == "native_names/TYPES" else [])
        bad = [(name, want, got) for name, want, src in rows if (got := value_row(st, wd, src)) != want]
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
