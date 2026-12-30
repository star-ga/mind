#!/usr/bin/env python3
"""Language conformance gate: the measured language status of this compiler.

The corpus in tests/lang_conformance/ holds small programs. ROWS.tsv gives each
program the verdict that the language specification (star-ga/mind-spec) demands
at three stages:

  check  `mindc check --no-fmt <file>` accepts or rejects (and, for a reject row
         that names one, the catalog error code of the first error);
  build  `mindc build <file> --backend native --out <image>` writes an image or
         refuses;
  run    the image exits with the status (and prints the stdout) the program
         defines; "-" means the program pins no value, and then the run must end
         by itself with an exit status 0..255 (no signal, no timeout).

A stage that ends by a signal, a timeout or an exit status that is not a
documented one is a crash: it differs from every expected verdict, so a crash,
a panic or a hang is never read as a rejection. The documented statuses: check
0 (accept) or 1 (compilation error); build 0 with an image (accept), 1
(compilation error) or 3 (refusal of the native backend, no image).

KNOWN_GAPS.tsv lists every row where the compiler of this tree differs from the
expected verdict, with the class of the difference and the measured first
diagnostic or refusal key. The gate is green only when the set of measured
differences equals that list exactly:
  * a new difference fails the gate;
  * a listed gap that no longer differs fails the gate (remove it in the same
    change, `--write-gaps` does it);
  * the number of listed gaps may never grow: it must not be above the count of
    any committed version of KNOWN_GAPS.tsv in the git history of HEAD (the
    gate reads that history, so an edit of the list alone can not raise it).

Classes: conformance-gap (the specification defines the program and check
rejects it, or a reject row gets another code), native-only-gap (check accepts,
the native backend refuses with a `lane.` key or its image runs wrong), loose
(the compiler accepts what the specification forbids), unkeyed-refusal (the
native backend refuses with no key), later (check accepts a form that 0.10.8
built and says that release 0.11 refuses it; without that warning the row is
loose). The class later has a count and a ratchet of its own, LATER_MOST.

docs/lang-conformance-status.md is GENERATED from the two data files
(`--write-status`); the gate run fails when the committed table differs from a
new generation. `--self-test` proves the three behaviours above and that a
wrong expected verdict is caught, on planted rows run through the real
compiler; it also runs this script itself as a child on planted corpora and
checks its exit status, so the exit path of the gate run is under test. The compiler is MINDC_BIN, else target/release/mindc of this
tree; there is no fallback to a `mindc` on PATH.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # the tree tracks no Python build products

# The corpus, measuring and self-test code lives in the parts `_lang_conformance_*.py` (moved out unchanged to keep each
# file under 400 lines). The names that lang_conformance_cd_gate.py, native_canary_gate.py and _native_canary_selftest.py
# import from this module are re-exported here.
from _lang_conformance_aux import _image_runner, _ratchet_cases, _safe  # noqa: E402,F401
from _lang_conformance_corpus import (  # noqa: E402,F401
    CORPUS, STATUS, CLASSES, GAP_FIELDS, LATER, ROW_FIELDS, CorpusError, _tsv, load_gaps, load_rows, resolve_mindc)
from _lang_conformance_judge import (  # noqa: E402,F401
    _git, _start, judge, measure_all, ratchet_error, refusal_key, render_status, status_fresh, write_gaps)
from _lang_conformance_selftest import self_test  # noqa: E402
from _selfhost_sources import core_limit_check  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="prove the gate on planted rows")
    ap.add_argument("--write-status", action="store_true", help="regenerate docs/lang-conformance-status.md")
    ap.add_argument("--write-gaps", action="store_true",
                    help="run, then drop closed gaps and update keys in KNOWN_GAPS.tsv; never adds a gap")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--corpus", type=pathlib.Path, default=CORPUS, help=argparse.SUPPRESS)  # the self-test
    ap.add_argument("--status", type=pathlib.Path, default=STATUS, help=argparse.SUPPRESS)  # plants its own
    ns = ap.parse_args(argv)
    corpus, status = ns.corpus, ns.status
    if ns.write_status:
        try:
            status.write_text(render_status(load_rows(corpus), load_gaps(corpus)[0]), encoding="utf-8")
        except CorpusError as error:
            print(f"error: {error}")
            return 1
        print(f"wrote {status}")
        return 0
    mindc = resolve_mindc()
    if mindc is None:
        print("FAIL  no compiler: set MINDC_BIN or build target/release/mindc")
        return 1
    if not core_limit_check(_image_runner):
        return 1
    if ns.self_test:
        return self_test(mindc, ns.workers)
    try:
        rows, (gaps, _) = load_rows(corpus), load_gaps(corpus)
        stale = status_fresh(corpus, status)
    except CorpusError as error:
        print(f"FAIL  corpus: {error}")
        return 1
    late = sum(g[0] == LATER for g in gaps.values())
    grown = ratchet_error(corpus, "KNOWN_GAPS.tsv", len(gaps) - late) or ratchet_error(
        corpus, "KNOWN_GAPS.tsv", late, later=True)
    if grown:
        print(f"FAIL  KNOWN_GAPS.tsv: {grown}")
        return 1
    print(f"ratchet: {len(gaps) - late} gaps listed and {late} of the class {LATER}, neither above any committed count")
    measured = measure_all(mindc, corpus, rows, ns.workers)
    lines, found = judge(rows, gaps, measured)
    if ns.write_gaps:
        new = {gid: found[gid] for gid in gaps if gid in found}
        write_gaps(corpus / "KNOWN_GAPS.tsv", new)
        added = sorted(set(found) - set(gaps))
        print(f"wrote KNOWN_GAPS.tsv: {len(new)} gaps ({len(gaps) - len(new)} closed); "
              f"{len(added)} new differences not added: {' '.join(added) or 'none'}")
        return 0 if not added else 1
    for ok, text in lines:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    for c in CLASSES:
        print(f"class {c}: {sum(g[0] == c for g in found.values())} measured, "
              f"{sum(g[0] == c for g in gaps.values())} listed")
    valid = [r for r in rows if r["check"] == "accept"]
    print(f"rows {len(rows)}, valid {len(valid)}, valid rows accepted end to end "
          f"{sum(r['id'] not in found for r in valid)}")
    if stale:
        print(f"FAIL  {stale}")
        return 1
    return 0 if all(ok for ok, _ in lines) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
