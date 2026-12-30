#!/usr/bin/env python3
"""Native canary gate: the cross-substrate canaries built by the pure-MIND native backend.

Each fixture of tests/cross_substrate_identity/, and each native-only one of tests/native_canaries/fixtures/ (the MLIR
suite does not run these), has one row in testdata/native_canaries/NATIVE_CANARIES.tsv.
A row composes one program: the kernel text, cut by function name from the SAME source that the MLIR gate
compiles (a constant of tests/cross_substrate_identity.rs or an example file), then the helpers and the driver
`main` of tests/native_canaries/. The program is built with `mindc build --backend native` in BUILDS new folders.

  gated    every build writes an image, the images are byte-equal and equal to the image column of the row
           (for the seed of the seed column), RUNS runs of the image exit 0 with one non-empty output, and the
           sha256 of that output EQUALS the committed avx2 line AND neon line of the fixture's
           reference_hashes.toml. The gate never blesses an output reference: a native output that differs
           is a native fault and the gate is red.
  refused  the native backend refuses the program (exit 1 or 3, no image) with the key of the row, which holds
           the function that the refusal names. A changed key is red until the row is edited. A refused row that builds now is red: it leaves the refused
           set only by becoming gated (a driver that prints the reference output, an image column).

Ratchets: a fixture that is gated in any committed version of the table and is not gated now is red (the
gated set never shrinks); every fixture folder has exactly one row. The source-note ratchet builds every
program of the conformance corpus (tests/lang_conformance) natively and reads the MIND note of each image:
n_type 2 (the hash of the source image, written when the IR twin refuses a function) must be listed in
testdata/native_canaries/SOURCE_NOTES_CLASS.tsv and n_type 1 must not; the count of that list may never be above
the count of any committed version of it. SOURCE_NOTES_STRING.tsv is a second, closed list for the String
programs that the native lane builds since the 0.10.5 seed (the IR twin has no String function), and
SOURCE_NOTES_UNIT.tsv a third for the program with a written result `unit` (the twin has no function with no
result), and SOURCE_NOTES_CONST.tsv a fourth for the constant with a calculation (the twin has no trace of it), and
SOURCE_NOTES_0109.tsv a fifth for the forms that the native path builds since the 0.10.9 seed: each of their rows must be a row of every committed version of its list, so a row may only leave.
CONSTRUCTS.tsv names each construct that the native backend builds: a gated canary uses it, or the row has a reason.

`--bless` writes the image and seed columns of gated rows whose only fault is the image or the seed, and
prints one `BLESS <id> native-x86 <image> <seed>` line each; it never writes an output reference.
`--route mlir` builds only the native-only fixtures, with `--backend mlir`, on x86_64 or aarch64: RUNS runs of each
program exit 0 and the sha256 of its output equals the avx2 line (reference() also requires the neon line to equal it).
`--release` needs no compiler and is a step of release.yml only: it is red while a native-only reference is proposed.
`--self-test` first builds one gated row with the real compiler (so with no compiler it fails and asserts
nothing), then proves each red verdict on planted rows, stand-in compilers and planted images.
The compiler is MINDC_BIN, else target/release/mindc of this tree; there is no fallback to a `mindc` on PATH.
Before any verdict it must build a probe program to an ELF image that exits 7: a file that is not the
compiler gives one FAIL line, exit 1, and no verdict.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import pathlib
import re
import struct
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True  # the tree tracks no Python build products

from lang_conformance_gate import (  # noqa: E402
    GAP_FIELDS, CorpusError, _image_runner, _start, _tsv, load_rows, ratchet_error, refusal_key, resolve_mindc)
from _native_canary_table import (  # noqa: E402,F401
    BUILDS, CORPUS, DATA, DRIVERS, FIELDS, FIXTURES, HELPERS, IMPORT, NOTES, NOTE_CLASS, NOTE_KEY, RUNS, STATUSES,
    CLOSED_LISTS, SUBSTRATES, TABLE, TIMEOUTS, Ctx, _rust_string, closed_list_error, fixture_roots, fn_text,
    gated_history_error, BASELINE, CONSTRUCTS, construct_cases, construct_errors, construct_text, emitter_sources, note_types,
    reference_guard_error, reference_state, release_verdict, inventory_error, load_table, reference, sha, source_text)
from _selfhost_sources import FROZEN_SEED, core_limit_check  # noqa: E402


def compose(ctx: Ctx, row: dict) -> str:
    """The program of one row: imports first, then kernel text, helpers and driver."""
    src = source_text(ctx.repo, row["source"])
    if row["driver"] == "-":
        return src  # the source is a whole program with its own main
    kernel = src if row["fns"] == "*" else "".join(fn_text(src, f) for f in row["fns"].split(","))
    kernel = re.sub(r"^(pub )?fn main\(", r"\1fn xsi_source_main(", kernel, flags=re.M)
    parts = [(ctx.drivers / HELPERS).read_text(encoding="utf-8"), kernel,
             (ctx.drivers / row["driver"]).read_text(encoding="utf-8")]
    imports = []
    for part in parts:
        imports += [m for m in IMPORT.findall(part) if m.strip() not in [i.strip() for i in imports]]
    body = [IMPORT.sub("", parts[1]), IMPORT.sub("", parts[0]), IMPORT.sub("", parts[2])]
    return "\n".join(i.strip() for i in imports) + "\n" + "\n".join(b.strip("\n") + "\n" for b in body)


def build(mindc: pathlib.Path, text: str | bytes, work: pathlib.Path, backend: str = "native") -> dict:
    """One build of `text` with `backend` in the new folder `work`."""
    work.mkdir(parents=True)
    (work / "p.mind").write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    argv = [str(mindc), "build", "p.mind", "--backend", backend, "--no-cache", "--out", "image"]
    rc, out, _ = _start(argv, work, TIMEOUTS["build"])
    image = work / "image"
    out = out.replace(str(work), "<work>")
    if rc == 0 and image.is_file():
        return {"kind": "image", "image": image, "sha": sha(image.read_bytes())}
    if rc in (1, 3) and not image.exists():
        at = re.search(r"\) in (?:std/\w+\.mind )?fn `(\w+)`", out)
        return {"kind": "refused", "key": refusal_key(out) + (f" in fn {at.group(1)}" if at else "")}
    end = "timeout" if rc == "timeout" else f"signal {-rc}" if rc < 0 else f"exit {rc}"
    return {"kind": "crash", "key": f"build: {end}" + (", image written" if image.exists() else ", no image")}


def measure_row(ctx: Ctx, row: dict, root: pathlib.Path) -> dict:
    """BUILDS builds in folders of other paths and depths; for an image, RUNS runs of the first one."""
    try:
        text = compose(ctx, row)
    except (CorpusError, OSError) as error:
        return {"kind": "crash", "key": f"compose: {error}"}
    builds = []
    for k in range(BUILDS):
        b = build(ctx.mindc, text, root / f"build{k}" / ("w" * (k + 1)))
        builds.append(b)
        if b["kind"] != "image":
            return b
    runs, first = [], b""
    for k in range(RUNS):
        rc, _, out = _start([str(builds[0]["image"])], root / "build0", TIMEOUTS["run"])
        runs.append((rc, sha(out), len(out)))
        first = first or out
    elf = builds[0]["image"].read_bytes()[:4] == b"\x7fELF"
    return {"kind": "image", "images": [b["sha"] for b in builds], "runs": runs, "elf": elf, "out": first}


def row_faults(row: dict, m: dict, ref: tuple[str | None, str], seed: str) -> list[str]:
    """Every fault of a gated row (empty: the row holds)."""
    if m["kind"] != "image":
        return [f"gated row {m['kind']} by native ({m['key']}): the gated set may not shrink"]
    faults = []
    if len(set(m["images"])) != 1:
        faults.append(f"image differs between builds ({', '.join(m['images'])})")
    if not m["elf"]:
        faults.append("the image is not an ELF file")
    if m["images"][0] != row["image_sha256"]:
        faults.append(f"image {m['images'][0]} != table image {row['image_sha256']}")
    if seed != row["seed_sha256"]:
        faults.append(f"seed changed ({seed} != table seed {row['seed_sha256']}): re-bless the image column")
    if any(rc != 0 for rc, _, _ in m["runs"]):
        faults.append(f"a run did not exit 0 ({sorted({str(rc) for rc, _, _ in m['runs']})})")
    if any(n == 0 for _, _, n in m["runs"]):
        faults.append("empty output")
    if len({h for _, h, _ in m["runs"]}) != 1:
        faults.append(f"output differs between {RUNS} runs")
    if ref[0] is None:
        faults.append(f"no committed reference: {ref[1]}")
    elif m["runs"][0][1] != ref[0]:
        faults.append(f"native output {m['runs'][0][1]} != committed reference {ref[0]}")
    return faults


def judge_row(row: dict, m: dict, ref: tuple[str | None, str], seed: str) -> tuple[bool, str]:
    rid = row["id"]
    if row["status"] == "refused":
        if m["kind"] == "refused" and m["key"] == row["key"]:
            return True, f"{rid}: refused ({row['key']}), as listed"
        if m["kind"] == "refused":
            return False, f"{rid}: listed key {row['key']}, measured {m['key']}: edit the row"
        if m["kind"] == "image":
            return False, (f"{rid}: refused row builds now: give it a driver that prints the reference output and "
                           "gate it (the refused set only shrinks)")
        return False, f"{rid}: {m['key']}"
    faults = row_faults(row, m, ref, seed)
    if faults:
        return False, f"{rid}: " + "; ".join(faults)
    return True, (f"{rid}: gated: image {m['images'][0]} ({BUILDS} builds equal, = table), output {m['runs'][0][1]} "
                  f"({RUNS} runs equal) = committed reference ({' = '.join(SUBSTRATES)})")



def route_row(ctx: Ctx, row: dict, backend: str, work: pathlib.Path) -> tuple[bool, str]:
    """One native-only fixture built with `backend` on this host: every run gives the reference output."""
    rid, ref = row["id"], reference(ctx.fixtures, row["id"])
    if ref[0] is None:
        return False, f"{rid}: no committed reference: {ref[1]}"
    b = build(ctx.mindc, compose(ctx, row), work, backend)
    if b["kind"] != "image":
        return False, f"{rid}: {backend} build {b['kind']} ({b['key']})"
    got = set()
    for _ in range(RUNS):
        rc, _, out = _start([str(b["image"])], work, TIMEOUTS["run"])
        got.add((rc, sha(out)))
    if got != {(0, ref[0])}:
        seen = ", ".join(f"exit {rc} {h}" for rc, h in sorted(got, key=str))
        return False, f"{rid}: {backend} output ({seen}) != committed reference {ref[0]}"
    return True, f"{rid}: {backend} output {ref[0]} ({RUNS} runs) = committed reference (avx2 line)"


def route_gate(ctx: Ctx, table: pathlib.Path, backend: str) -> int:
    """Every fixture of the native-only root through route_row; no such fixture, or one with no row, is red."""
    try:
        rows = {r["id"]: r for r in load_table(table)}
    except CorpusError as error:
        print(f"FAIL  table: {error}")
        return 1
    ids = sorted(p.parent.name for p in fixture_roots(ctx.fixtures)[1].glob("*/reference_hashes.toml"))
    lines = [(bool(ids) and set(ids) <= set(rows), f"route {backend}: {len(ids)} native-only fixtures, each with a row; "
              f"references: {reference_state(ctx.fixtures, DATA)}")]
    with tempfile.TemporaryDirectory(prefix="native-canary-route-") as tmp:
        lines += [route_row(ctx, rows[i], backend, pathlib.Path(tmp) / i) for i in ids if i in rows]
    for ok, text in lines:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    return 0 if all(ok for ok, _ in lines) else 1


def measure_notes(mindc: pathlib.Path, programs: dict[str, pathlib.Path], workers: int) -> dict[str, str]:
    """For each program: 'refused', 'crash ...', or 'n_type <k>' of the one MIND note of its native image."""
    def one(item: tuple[int, str]) -> str:
        n, pid = item
        b = build(mindc, programs[pid].read_bytes(), root / f"n{n}")  # a lexical row may hold any bytes
        if b["kind"] != "image":
            return b["kind"] if b["kind"] == "refused" else f"crash {b['key']}"
        types = note_types(b["image"].read_bytes())
        return f"n_type {types[0]}" if types and len(types) == 1 else f"no single MIND note ({types})"

    with tempfile.TemporaryDirectory(prefix="native-canary-notes-") as tmp:
        root = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(zip(programs, pool.map(one, enumerate(programs))))


def load_notes(path: pathlib.Path) -> set[str]:
    listed = set()
    for g in _tsv(path, GAP_FIELDS):
        if g["id"] in listed or g["class"] != NOTE_CLASS or g["key"] != NOTE_KEY:
            raise CorpusError(f"{path.name}: row {g['id']}: given once, class {NOTE_CLASS}, key {NOTE_KEY}")
        listed.add(g["id"])
    return listed


def judge_notes(listed: set[str], measured: dict[str, str]) -> list[tuple[bool, str]]:
    lines = []
    for pid in sorted(measured):
        got = measured[pid]
        if got in ("refused", "n_type 1") and pid not in listed:
            continue
        if got == NOTE_KEY and pid in listed:
            lines.append((True, f"source note: {pid} ({NOTE_KEY}), as listed"))
        elif got == NOTE_KEY:
            lines.append((False, f"source note: new source note {pid} ({NOTE_KEY}) is not listed: the count may only fall"))
        elif pid in listed:
            lines.append((False, f"source note: listed {pid} has no source note now ({got}): remove it from the list"))
        else:
            lines.append((False, f"source note: {pid}: {got}"))
    lines += [(False, f"source note: listed {pid} names no corpus program") for pid in sorted(listed - set(measured))]
    images = sum(v.startswith("n_type") for v in measured.values())
    notes = sum(v == NOTE_KEY for v in measured.values())
    lines.append((all(ok for ok, _ in lines), f"source notes: {notes} of {images} corpus images carry {NOTE_KEY}, "
                                             f"{len(listed)} listed"))
    return lines


PROBE = "fn main() -> i64 {\n    return 7;\n}\n"


def probe_error(mindc: pathlib.Path, backend: str = "native") -> str:
    """'' when `mindc` builds a probe program to an ELF image that exits 7, else why not (then nothing is asserted)."""
    with tempfile.TemporaryDirectory(prefix="native-canary-probe-") as tmp:
        b = build(mindc, PROBE, pathlib.Path(tmp) / "probe", backend)
        if b["kind"] != "image" or b["image"].read_bytes()[:4] != b"\x7fELF":
            return f"{mindc} does not build a probe program to a {backend} ELF image ({b.get('key', 'not an ELF file')})"
        rc, _, _ = _start([str(b["image"])], pathlib.Path(tmp), TIMEOUTS["run"])
        return "" if rc == 7 else f"the probe image of {mindc} exits {rc}, not 7"


def seed_sha(repo: pathlib.Path) -> tuple[str, str]:
    raw = os.environ.get("MINDC_NATIVE_ELF")
    path = pathlib.Path(raw) if raw else repo / FROZEN_SEED
    return (sha(path.read_bytes()), "") if path.is_file() else ("", f"no native seed at {path}")


def run_rows(ctx: Ctx, rows: list[dict], workers: int) -> list[tuple[dict, dict]]:
    with tempfile.TemporaryDirectory(prefix="native-canary-") as tmp:
        root = pathlib.Path(tmp)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            got = list(pool.map(lambda nr: measure_row(ctx, nr[1], root / f"r{nr[0]}"), enumerate(rows)))
    return list(zip(rows, got))


def write_table(path: pathlib.Path, rows: list[dict]) -> None:
    head = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("#")]
    body = ["\t".join(FIELDS)] + ["\t".join(r[f] for f in FIELDS) for r in rows]
    path.write_text("\n".join(head + body) + "\n", encoding="utf-8")


def bless(ctx: Ctx, table: pathlib.Path, rows: list[dict], workers: int) -> int:
    """Write image and seed of gated rows whose only faults are those two; never an output reference."""
    out, bad = [], 0
    gated = [r for r in rows if r["status"] == "gated"]
    for row, m in run_rows(ctx, gated, workers):
        faults = row_faults(row, m, reference(ctx.fixtures, row["id"]), ctx.seed)
        other = [f for f in faults if not f.startswith(("image ", "seed changed"))
                 or f.startswith("image differs")]
        if other:
            bad += 1
            print(f"not blessed {row['id']}: " + "; ".join(other))
        elif faults:
            row.update(image_sha256=m["images"][0], seed_sha256=ctx.seed)
            out.append(f"BLESS {row['id']} native-x86 {m['images'][0]} {ctx.seed}")
    if not bad:
        write_table(table, rows)
    print("\n".join(out) or "no image to bless")
    return 1 if bad else 0


def construct_line(ctx: Ctx, path: pathlib.Path) -> tuple[bool, str]:
    """CONSTRUCTS.tsv against the gated programs of this tree and the sources of the emitter."""
    try:
        programs = {r["id"]: compose(ctx, r) for r in load_table(TABLE) if r["status"] == "gated"}
        bad, rows = construct_errors(ctx.repo, path, programs, emitter_sources(ctx.repo))
    except (CorpusError, OSError, LookupError, StopIteration) as error:  # a form that the reader does not know is red
        return False, f"constructs: {type(error).__name__}: {error}"
    return not bad, construct_text(bad, rows)


def gate(ctx: Ctx, table: pathlib.Path, notes: pathlib.Path, corpus: pathlib.Path, workers: int) -> int:
    try:
        rows = load_table(table)
        listed = load_notes(notes)
        closed = [(label, notes.with_name(path.name)) for label, path in CLOSED_LISTS]
        closed = [(label, path, load_notes(path)) for label, path in closed]
        every, owner = set(listed), dict.fromkeys(listed, notes.name)
        for _, path, ids in closed:
            if every & ids:
                twice = sorted(every & ids)[0]
                raise CorpusError(f"{path.name}: {twice} is a row of {owner[twice]} too")
            every |= ids
            owner.update(dict.fromkeys(ids, path.name))
        programs = {r["id"]: corpus / f"{r['id']}.mind" for r in load_rows(corpus)}
    except CorpusError as error:
        print(f"FAIL  table: {error}")
        return 1
    lines = []
    why = inventory_error(ctx.fixtures, rows)
    lines.append((not why, f"inventory: {len(rows)} rows, one per fixture folder" + (f" ({why})" if why else "")))
    why = gated_history_error(table, rows)
    lines.append((not why, "gated set: no fixture gated in a committed version is refused now" + (f" ({why})" if why else "")))
    why = ratchet_error(notes.parent, notes.name, len(listed))
    lines.append((not why, f"source-note list: {len(listed)} listed, not above any committed count" + (f" ({why})" if why else "")))
    for label, path, ids in closed:
        why = closed_list_error(path, ids)
        lines.append((not why, f"{label} source-note list: {len(ids)} listed, each a row of every committed version"
                      + (f" ({why})" if why else "")))
    why = reference_guard_error(ctx.fixtures, notes.parent)
    lines.append((not why, f"native-only references: {reference_state(ctx.fixtures, notes.parent)}" + (f" ({why})" if why else "")))
    lines.append(construct_line(ctx, notes.with_name(CONSTRUCTS.name)))
    for row, m in run_rows(ctx, rows, workers):
        lines.append(judge_row(row, m, reference(ctx.fixtures, row["id"]), ctx.seed))
    lines += judge_notes(every, measure_notes(ctx.mindc, programs, workers))
    for ok, text in lines:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    gated = sum(r["status"] == "gated" for r in rows)
    print(f"rows {len(rows)}: gated {gated}, refused {len(rows) - gated}")
    return 0 if all(ok for ok, _ in lines) else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true", help="prove each red verdict; needs the compiler")
    ap.add_argument("--bless", action="store_true", help="write the image and seed columns of gated rows")
    ap.add_argument("--route", choices=("mlir",), help="only the native-only fixtures, built with this backend")
    ap.add_argument("--release", action="store_true", help="release path: red while a native-only reference is proposed")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    for name, default in (("table", TABLE), ("notes", NOTES), ("corpus", CORPUS), ("fixtures", FIXTURES),
                          ("repo", REPO)):  # the self-test plants its own
        ap.add_argument(f"--{name}", type=pathlib.Path, default=default, help=argparse.SUPPRESS)
    ns = ap.parse_args(argv)
    if ns.release:
        ok, text = release_verdict(ns.fixtures, ns.notes.parent)
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
        return 0 if ok else 1
    mindc = resolve_mindc()
    if mindc is None:  # no compiler: nothing is asserted
        print("FAIL  no compiler: MINDC_BIN (else target/release/mindc of this tree) is not an executable file")
        return 1
    seed, why = seed_sha(ns.repo)
    if why:
        print(f"FAIL  {why}")
        return 1
    if not core_limit_check(_image_runner):
        return 1
    why = probe_error(mindc, ns.route or "native")
    if why:  # a file that is not the compiler: nothing is asserted
        print(f"FAIL  no compiler: {why}")
        return 1
    ctx = Ctx(mindc=mindc, repo=ns.repo, fixtures=ns.fixtures, drivers=ns.repo / "tests" / "native_canaries", seed=seed)
    if ns.route:
        return route_gate(ctx, ns.table, ns.route)
    if ns.self_test:
        from _native_canary_selftest import self_test
        return self_test(ctx, ns.workers)
    if ns.bless:
        try:
            rows = load_table(ns.table)
        except CorpusError as error:
            print(f"error: {error}")
            return 1
        return bless(ctx, ns.table, rows, ns.workers)
    return gate(ctx, ns.table, ns.notes, ns.corpus, ns.workers)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
