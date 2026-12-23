#!/usr/bin/env python3
# Copyright 2026 STARGA Inc.
# Licensed under the Apache License, Version 2.0.
"""Each fixed size of the compiler image has one row in testdata/fixed_tables.tsv that says what happens at its end.
stdlib_manifest_lint.py runs this check and its cases."""
import collections
import pathlib
import re

from _selfhost_sources import COMPILER_COMPONENTS

_HERE = pathlib.Path(__file__).resolve().parent

TABLE_LIST = "testdata/fixed_tables.tsv"
# What may happen at the end of a table of fixed size. `unnamed` is a refusal without its reason: UNNAMED_PIN only goes down.
TABLE_ENDS = {"fits", "named", "sink", "sound", "bounded", "code", "walk", "unnamed"}
UNNAMED_PIN = 20
_TABLE_BOUNDS = {62, 63, 64, 127, 128, 255, 256, 257, 511, 512, 1023, 1024, 2047, 2048, 4095, 4096, 8191, 8192, 16384, 32768, 65535, 65536}


def fixed_table_sites(sources):
    """{(file, fn, kind, size): count} of the compiler image: a block of constant size (256 bytes or more), a `*_cap` function, a compare with a table size."""
    sites = collections.Counter()
    for name, text in sources:
        fn = ""
        for line in text.split("\n"):
            code = line.split("//")[0]
            if head := re.match(r"(?:pub )?fn (\w+)", code):
                fn = head.group(1)
                if fn.endswith("_cap"):
                    sites[(name, fn, "cap", fn)] += 1
            for m in re.finditer(r"__mind_alloc\(([\d +*()]+)\)", code):
                size = 1 if "+" not in m.group(1) else 0
                for term in m.group(1).replace("(", "").replace(")", "").split("+"):
                    product = 1
                    for factor in term.split("*"):
                        product *= int(factor or 1)
                    size = product if "+" not in m.group(1) else size + product
                if size >= 256:
                    sites[(name, fn, "block", str(size))] += 1
            for m in re.finditer(r">=? (\d+) \{", code):
                if int(m.group(1)) in _TABLE_BOUNDS:
                    sites[(name, fn, "bound", m.group(1))] += 1
    return sites


def fixed_table_errors(sources=None, rows_text=None):
    """Each fixed size of the image has one row in TABLE_LIST, and each row has its site."""
    sources = image_sources() if sources is None else sources
    rows_text = (_HERE / TABLE_LIST).read_text(encoding="utf-8") if rows_text is None else rows_text
    rows, errors = {}, []
    for line in rows_text.split("\n"):
        if line and line[0] != "#":
            f, fn, kind, size, count, end, _why = line.split("\t")
            rows[(f, fn, kind, size)] = int(count)
            if end not in TABLE_ENDS:
                errors.append(f"{TABLE_LIST}: {f} {fn} {size}: a table may not end with `{end}`")
    unnamed = sum(line.split("\t")[5] == "unnamed" for line in rows_text.split("\n") if line and line[0] != "#")
    if unnamed != UNNAMED_PIN:
        errors.append(f"{TABLE_LIST}: {unnamed} refusals without a reason, UNNAMED_PIN is {UNNAMED_PIN} (it only goes down)")
    sites = fixed_table_sites(sources)
    for key in sorted(set(sites) | set(rows)):
        if sites.get(key, 0) != rows.get(key, 0):
            errors.append(f"fixed size {' '.join(key)}: {sites.get(key, 0)} in the source, {rows.get(key, 0)} in {TABLE_LIST} "
                          "(use nb_table.mind, or add the row that says what happens at its end)")
    return errors


def image_sources():
    """The text of main.mind and of each part of the compiler image, drivers left out."""
    names = ["main.mind", *(pathlib.Path(c).name for c in COMPILER_COMPONENTS if "driver" not in c)]
    return [(n, (_HERE / n).read_text(encoding="utf-8")) for n in names]


def fixed_table_cases():
    """(label, passed) of the self-test: the committed image passes; a new table, a second one, a lost row and a bad end are each red."""
    image, rows = image_sources(), (_HERE / TABLE_LIST).read_text(encoding="utf-8")
    first = next(line for line in rows.split("\n") if "\tsink\t" in line)
    return (
        ("fixed tables: the committed image and its list agree", not fixed_table_errors(image, rows)),
        ("fixed tables: a new block with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f() -> i64 {\n    __mind_alloc(512 * 8)\n}")], rows))),
        ("fixed tables: a new bound with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f(n: i64) -> i64 {\n    if n >= 4096 {\n        return 0;\n    }\n    n\n}")], rows))),
        ("fixed tables: a new `_cap` function with no row is refused", bool(fixed_table_errors([*image, ("nb_new.mind", "pub fn f_cap() -> i64 {\n    4096\n}")], rows))),
        ("fixed tables: a table that drops its rows is refused", bool(fixed_table_errors(image, rows.replace(first, first.replace("\tsink\t", "\tdrops\t"))))),
        ("fixed tables: a row without its site is refused", bool(fixed_table_errors(image, rows + "main.mind\tgone\tblock\t4096\t1\tsink\tx\n"))))
