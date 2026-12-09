#!/usr/bin/env python3
"""Language conformance gate, check-driver column: the measured verdict of the pure-MIND check driver.

The corpus in tests/lang_conformance/ (see lang_conformance_gate.py) gives each program the check verdict
that the language specification demands: accept, or reject (with the catalog error code of the first
error when the row names one). This gate runs each program through the pure-MIND check driver
(examples/mindc_mind/check_driver.mind, built to a native ELF the way self_host_check_driver_smoke.py
builds it) and compares the measured verdict with the expected one. No compile path uses this front end
yet: the column measures it on its own.

A run of the driver gives: exit 0 = accept; exit 1 = reject, with its first diagnostic (the first
`ERROR:` line, else the first line) and the catalog code in it, if any. Any other end of the run (a
signal, a timeout, another exit status) is a crash and differs from every expected verdict.

CD_KNOWN_GAPS.tsv lists every row where the measured verdict differs, with its class and the measured
first diagnostic. The gate is green only when the set of measured differences equals that list exactly:
a new difference fails, a listed gap that no longer differs fails, and the number of listed gaps may
never be above the count of any committed version of the list in the git history of HEAD (a shallow
clone or a tree with no history is refused). Classes: accepts-forbidden (the driver accepts what the
specification forbids), refuses-defined (it refuses what the specification defines), other-code (a
reject row whose named code is not the measured one), crash.

docs/lang-conformance-cd-status.md is GENERATED from ROWS.tsv and CD_KNOWN_GAPS.tsv (`--write-status`);
the gate run fails when it is stale. `--write-gaps` drops closed gaps and updates keys, never adds one.
`--self-test` proves the gate on planted rows with stand-in drivers, and runs this script as a child.
It first builds the real check driver and runs it on one planted accept and one planted reject program,
so the self-test too fails (and asserts nothing) when the self-host .so is absent or cannot build it.
The driver is built from MINDC_SO (the self-host .so, as the smoke resolves it).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import os
import pathlib
import re
import shutil
import stat
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # the tree tracks no Python build products

from lang_conformance_gate import (  # noqa: E402
    GAP_FIELDS, CorpusError, _image_runner, _start, _tsv, load_rows, ratchet_error)
from _selfhost_sources import core_limit_check  # noqa: E402

CORPUS = REPO / "tests" / "lang_conformance"
GAPS = "CD_KNOWN_GAPS.tsv"
STATUS = REPO / "docs" / "lang-conformance-cd-status.md"
CLASSES = ("accepts-forbidden", "refuses-defined", "other-code", "crash")
TIMEOUT = 60
STD_ARG = "--std-src="  # the bundled std text, for the rules that resolve a name against std


def load_gaps(corpus: pathlib.Path) -> dict[str, tuple[str, str]]:
    gaps = {}
    for g in _tsv(corpus / GAPS, GAP_FIELDS):
        if g["id"] in gaps:
            raise CorpusError(f"{GAPS}: row {g['id']} is listed twice")
        if g["class"] not in CLASSES or not g["key"]:
            raise CorpusError(f"{GAPS}: row {g['id']}: class is one of {', '.join(CLASSES)}, key is not empty")
        gaps[g["id"]] = (g["class"], g["key"])
    return gaps


def first_diag(text: str) -> tuple[str, str]:
    """(key, code) of a reject: the first `ERROR:` line, else the first line; its catalog code, else -."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    errs = [ln for ln in lines if ln.startswith("ERROR:")]
    key = (errs or lines or ["no message"])[0][:120].rstrip()
    code = re.search(r"\bE\d{4}\b", key)
    return key, code.group(0) if code else "-"


def measure(driver: pathlib.Path, program: pathlib.Path, work: pathlib.Path, std: pathlib.Path | None,
            timeout: int = TIMEOUT) -> dict:
    """One run of the driver on one program, by path, in its own folder."""
    work.mkdir(parents=True)
    src = work / program.name
    shutil.copyfile(program, src)
    argv = [str(driver), src.name] + ([f"{STD_ARG}{std}"] if std else [])
    rc, text, _ = _start(argv, work, timeout)
    if rc == 0:
        return {"check": "accept", "key": "", "code": "-"}
    if rc == 1:
        key, code = first_diag(text)
        return {"check": "reject", "key": key, "code": code}
    end = "timeout" if rc == "timeout" else f"signal {-rc}" if rc < 0 else f"exit {rc}"
    return {"check": "crash", "key": end, "code": "-"}


def difference(row: dict, m: dict) -> tuple[str, str] | None:
    """(class, key) when the measured check verdict differs from the expected one, else None."""
    if m["check"] == "crash":
        return "crash", m["key"]
    if row["check"] == "accept":
        return ("refuses-defined", m["key"]) if m["check"] == "reject" else None
    if m["check"] == "accept":
        return "accepts-forbidden", "check accepts"
    if row["code"] != "-" and m["code"] != row["code"]:
        return "other-code", m["key"]
    return None


def measure_all(driver: pathlib.Path, corpus: pathlib.Path, rows: list[dict], workers: int,
                std: pathlib.Path | None) -> dict[str, dict]:
    with tempfile.TemporaryDirectory(prefix="lang-conformance-cd-") as tmp:
        root = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {r["id"]: pool.submit(measure, driver, corpus / f"{r['id']}.mind", root / f"w{n}", std)
                    for n, r in enumerate(rows)}
            return {rid: job.result() for rid, job in jobs.items()}


def judge(rows: list[dict], gaps: dict, measured: dict[str, dict]) -> tuple[list[tuple[bool, str]], dict]:
    """One (ok, text) per row, plus a line per listed gap that names no row; and the measured differences."""
    found, lines = {}, []
    for r in sorted(rows, key=lambda r: r["id"]):
        got = difference(r, measured[r["id"]])
        if got:
            found[r["id"]] = got
        want = gaps.get(r["id"])
        if got == want:
            lines.append((True, f"{r['id']}: " + ("expected verdict" if got is None else f"listed {got[0]} ({got[1]})")))
        elif want is None:
            lines.append((False, f"{r['id']}: new difference {got[0]} ({got[1]}); fix it or list it"))
        elif got is None:
            lines.append((False, f"{r['id']}: listed {want[0]} no longer differs; remove it from {GAPS}"))
        else:
            lines.append((False, f"{r['id']}: listed {want[0]} ({want[1]}), measured {got[0]} ({got[1]})"))
    lines += [(False, f"{gid}: listed gap names no row of ROWS.tsv") for gid in sorted(set(gaps) - {r["id"] for r in rows})]
    return lines, found


def counts(rows: list[dict], gaps: dict) -> tuple[int, int]:
    """(rows with the expected check verdict, rows with the expected verdict and code)."""
    verdict = sum(r["id"] not in gaps or gaps[r["id"]][0] == "other-code" for r in rows)
    return verdict, sum(r["id"] not in gaps for r in rows)


def render_status(rows: list[dict], gaps: dict) -> str:
    out = ["# Language conformance status: the pure-MIND check driver", "",
           "Generated by `examples/mindc_mind/lang_conformance_cd_gate.py --write-status` from",
           f"`tests/lang_conformance/ROWS.tsv` and `tests/lang_conformance/{GAPS}`. Do not edit by hand:",
           "the gate fails when this file differs from a new generation. See `docs/lang-conformance.md`.", "",
           "Each row is checked by the pure-MIND check driver (`examples/mindc_mind/check_driver.mind`), which",
           "no compile path uses yet. A row is as expected when it is not in the gap list.", "",
           "| family | rows | valid rows | reject rows | expected check verdict | expected verdict and code |",
           "|---|---|---|---|---|---|"]
    for name in [*sorted({r["id"].split("/")[0] for r in rows}), "all"]:
        part = [r for r in rows if name == "all" or r["id"].startswith(name + "/")]
        valid = sum(r["check"] == "accept" for r in part)
        verdict, code = counts(part, gaps)
        out.append(f"| {name} | {len(part)} | {valid} | {len(part) - valid} | {verdict} | {code} |")
    out += ["", "## Gaps by class", "", "| class | rows |", "|---|---|"]
    out += [f"| {c} | {sum(g[0] == c for g in gaps.values())} |" for c in CLASSES]
    for c in CLASSES:
        listed = sorted(gid for gid, g in gaps.items() if g[0] == c)
        out += ["", f"### {c}", ""] + (["None."] if not listed else ["| row | measured first diagnostic |", "|---|---|"])
        out += [f"| `{gid}` | `{gaps[gid][1].replace('|', chr(92) + '|')}` |" for gid in listed]
    return "\n".join(out) + "\n"


def write_gaps(path: pathlib.Path, gaps: dict) -> None:
    body = ["# Rows where the pure-MIND check driver differs from the expected check verdict (docs/lang-conformance.md).",
            "# The count may never grow: the gate compares it with every committed version of this file.",
            "\t".join(GAP_FIELDS)]
    body += [f"{gid}\t{c}\t{k}" for gid, (c, k) in sorted(gaps.items())]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def status_fresh(corpus: pathlib.Path, status: pathlib.Path) -> str:
    """'' when the committed table equals a new generation, else why not."""
    want = render_status(load_rows(corpus), load_gaps(corpus))
    have = status.read_text(encoding="utf-8") if status.is_file() else None
    return "" if have == want else f"{status.name} is stale: run --write-status and commit it"


def std_text(out: pathlib.Path, repo: pathlib.Path = REPO) -> pathlib.Path:
    """The bundled std modules of the host (IMPLICIT_STD_MODULES), concatenated, for the name rules."""
    rs = (repo / "src" / "project" / "stdlib" / "load.rs").read_text(encoding="utf-8")
    table = rs.split("IMPLICIT_STD_MODULES: &[&str] = &[", 1)[1].split("];", 1)[0]
    mods = re.findall(r'"std\.([a-z0-9_]+)"', table)
    if not mods:
        raise CorpusError("load.rs: IMPLICIT_STD_MODULES names no module")
    out.write_bytes(b"\n".join((repo / "std" / f"{m}.mind").read_bytes() for m in mods) + b"\n")
    return out


def build_driver(out: pathlib.Path) -> str:
    """'' when the check driver ELF is written to `out` (built as the smoke builds it), else why not."""
    try:
        import self_host_check_driver_smoke as smoke  # resolves MINDC_SO strictly, as the smoke does
    except SystemExit as error:
        return f"no self-host .so: {error}"
    if not smoke.SO.exists():
        return f"no self-host .so: {smoke.SO} is missing"
    try:  # a file that is not the self-host .so is a refusal, not a traceback
        lib = ctypes.CDLL(str(smoke.SO))
        lib.selftest_native_elf_hb.restype = ctypes.c_int64
        lib.selftest_native_elf_hb.argtypes = [ctypes.c_int64] * 4
        elf = smoke.build_check_elf(lib)
    except (OSError, AttributeError) as error:
        return f"the self-host .so {smoke.SO} cannot build the driver: {type(error).__name__}: {error}"
    if not elf:
        return "the check driver compiled to an empty ELF"
    out.write_bytes(elf)
    out.chmod(out.stat().st_mode | stat.S_IEXEC)
    return ""


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="prove the gate on planted rows and stand-in drivers")
    ap.add_argument("--write-status", action="store_true", help="regenerate docs/lang-conformance-cd-status.md")
    ap.add_argument("--write-gaps", action="store_true", help=f"run, then drop closed gaps and update keys in {GAPS}")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--corpus", type=pathlib.Path, default=CORPUS, help=argparse.SUPPRESS)  # the self-test
    ap.add_argument("--status", type=pathlib.Path, default=STATUS, help=argparse.SUPPRESS)  # plants its own
    ap.add_argument("--driver", type=pathlib.Path, help=argparse.SUPPRESS)  # a stand-in driver of the self-test
    ns = ap.parse_args(argv)
    corpus, status = ns.corpus, ns.status
    if ns.write_status:
        try:
            status.write_text(render_status(load_rows(corpus), load_gaps(corpus)), encoding="utf-8")
        except CorpusError as error:
            print(f"error: {error}")
            return 1
        print(f"wrote {status}")
        return 0
    if not core_limit_check(_image_runner):
        return 1
    if ns.self_test:
        with tempfile.TemporaryDirectory(prefix="lang-conformance-cd-real-") as tmp:
            real = pathlib.Path(tmp) / "check.elf"
            why = build_driver(real)
            if why:  # no compiler: the self-test asserts nothing, as the corpus mode
                print(f"FAIL  no check driver: {why}")
                return 1
            from _lang_conformance_cd_selftest import self_test  # noqa: E402  (the self-test part imports this module)
            return self_test(ns.workers, real, std_text(pathlib.Path(tmp) / "std.mind"))
    try:
        rows, gaps = load_rows(corpus), load_gaps(corpus)
        stale = status_fresh(corpus, status)
    except CorpusError as error:
        print(f"FAIL  corpus: {error}")
        return 1
    grown = ratchet_error(corpus, GAPS, len(gaps))
    if grown:
        print(f"FAIL  {GAPS}: {grown}")
        return 1
    print(f"ratchet: {len(gaps)} gaps listed, not above any committed count")
    with tempfile.TemporaryDirectory(prefix="lang-conformance-cd-driver-") as tmp:
        driver, std = ns.driver, None
        if driver is None:
            driver = pathlib.Path(tmp) / "check.elf"
            why = build_driver(driver)
            std = None if why else std_text(pathlib.Path(tmp) / "std.mind")
        else:
            why = "" if driver.is_file() else f"{driver} is not a file"
        if why:
            print(f"FAIL  no check driver: {why}")
            return 1
        measured = measure_all(driver, corpus, rows, ns.workers, std)
    lines, found = judge(rows, gaps, measured)
    if ns.write_gaps:
        new = {gid: found[gid] for gid in gaps if gid in found}
        write_gaps(corpus / GAPS, new)
        added = sorted(set(found) - set(gaps))
        print(f"wrote {GAPS}: {len(new)} gaps ({len(gaps) - len(new)} closed); "
              f"{len(added)} new differences not added: {' '.join(added) or 'none'}")
        return 0 if not added else 1
    for ok, text in lines:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    for c in CLASSES:
        print(f"class {c}: {sum(g[0] == c for g in found.values())} measured, {sum(g[0] == c for g in gaps.values())} listed")
    verdict, code = counts(rows, found)
    print(f"rows {len(rows)}, expected check verdict {verdict}, expected verdict and code {code}")
    if stale:
        print(f"FAIL  {stale}")
        return 1
    return 0 if all(ok for ok, _ in lines) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
