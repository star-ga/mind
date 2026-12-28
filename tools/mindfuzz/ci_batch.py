#!/usr/bin/env python3
"""MIND-Fuzz deterministic batch GENERATOR -> cross-substrate reference corpus.

This script is the MAINTAINER-RUN generator for the committed corpus. CI does
NOT invoke it: no workflow, script or gate in this repo runs ci_batch.py. It is
run by hand when the corpus needs regenerating, and the result is committed.

What it does: fuzzes a FIXED set of (seed, iters) pairs with the deterministic
template mutator (--no-llm equivalent: never calls an LLM, no clock, no RNG,
counter-only instruction selection), and stages every survivor as a candidate
cross-substrate workload (the survivor program + the host's canonical output
hash) under tests/mindfuzz_cross_substrate/staged/.

What CONSUMES the corpus: `mindfuzz_staged_corpus_replay` in
tests/mindfuzz_cross_substrate.rs. It reads staged/manifest.tsv, recompiles each
survivor, drives the recorded entry over the recorded canonical argument vector,
and asserts the sha256 of the little-endian i64 returns equals the committed
reference hash. The `cross_substrate_identity` CI matrix runs that test file on
BOTH avx2 (ubuntu-24.04) and neon (ubuntu-24.04-arm), so the neon runner asserts
byte-identity against the avx2-blessed hash — that IS the wedge oracle.

  History: until this replay existed the staged corpus was WRITE-ONLY. Nothing
  read staged/ or manifest.tsv, so every reference hash in it was inert and this
  docstring described a check that was never performed. Do not re-word this back
  into the passive voice without confirming the reader is named and real.

DESTRUCTIVE: generate() rmtree()s the output directory before regenerating it.
It removes only an empty folder or a staging folder (manifest.tsv plus .mind
files); any other folder is refused. Keep ONLY generated corpus files in staged/. Ad-hoc crash reproducers from a
failing gate run go to the sibling tests/mindfuzz_cross_substrate/reproducers/
precisely so this rmtree can never eat them.

Determinism contract (every run produces byte-identical staging):
  * fixed BATCH below (seed file + iteration budget), in fixed order;
  * template mutator only (use_llm=False), counter-seeded instruction choice;
  * canonical-driver args are LCG-seeded from a fixed constant;
  * manifest.tsv lines are written in batch order; the survivor .mind files are
    the exact mutated text.

Usage:
  python3 ci_batch.py --out <staging_dir>          # regenerate the staging dir
  python3 ci_batch.py --out <dir> --check          # fail if it differs from
                                                   #   the committed staging dir
  python3 ci_batch.py --self-test [--mindc PATH]   # the guards of the fuzzer

After regenerating, re-run the consumer so the new references are proven to
replay before they are committed:
  cargo test --release --features "mlir-build std-surface cross-module-imports" \\
      --test mindfuzz_cross_substrate -- mindfuzz_staged_corpus_replay --nocapture
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import fuzz_loop

HERE = Path(__file__).resolve().parent

# The FIXED deterministic batch. Each entry fuzzes a seed for a fixed budget with
# the template mutator. Keep this small + scalar-entry so CI is fast and every
# survivor is canonical-drivable (exposes `f(i64)->i64`). The scalar_arith seed
# accretes redundant lets / dead conditionals / counting loops / widenings onto a
# pure-integer function — exactly the SSA-lowering surface the wedge must keep
# byte-identical across ISAs.
BATCH: list[tuple[str, int]] = [
    ("scalar_arith.mind", 6),
    ("scalar_accum.mind", 6),
]

# Default committed staging dir (relative to the repo root, two levels up).
DEFAULT_OUT = HERE.parents[1] / "tests" / "mindfuzz_cross_substrate" / "staged"


def _is_staging_dir(out: Path) -> bool:
    """True for a folder that this script may remove: empty, or a manifest.tsv
    with nothing beside it but .mind files."""
    if out.is_symlink() or not out.is_dir():
        return False
    held = list(out.iterdir())
    return not held or ((out / "manifest.tsv").is_file() and all(
        p.is_file() and (p.name == "manifest.tsv" or p.suffix == ".mind") for p in held))


def generate(out: Path) -> int:
    if out.exists():
        if not _is_staging_dir(out):
            print(f"ERROR: {out} is not a staging folder, it is left as it is", file=sys.stderr)
            return 2
        shutil.rmtree(out)
    out.mkdir(parents=True)
    total = 0
    for seed_name, iters in BATCH:
        seed = HERE / "seeds" / seed_name
        print(f"\n=== batch: seed={seed_name} iters={iters} (template mutator) ===")
        # use_llm=False -> fully deterministic; stage_dir=out -> survivors staged.
        rc = fuzz_loop.run(seed, iters, False, HERE / "mutations.txt", out)
        if rc not in (0,):
            # 3 = a violation, 4 = the seed does not compile. Surface it loudly.
            print(f"!! batch seed {seed_name} returned rc={rc}")
            return rc
    manifest = out / "manifest.tsv"
    if manifest.exists():
        total = sum(1 for ln in manifest.read_text().splitlines() if ln.strip())
    print(f"\n[ci_batch] staged {total} candidate(s) into {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="MIND-Fuzz deterministic CI batch")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true",
                    help="regenerate into a temp dir and assert it byte-matches "
                         "the committed staging dir (CI reproducibility gate)")
    ap.add_argument("--self-test", action="store_true",
                    help="check the guards of the fuzzer against program text")
    ap.add_argument("--mindc", type=Path, default=None, help="the compiler of --self-test")
    args = ap.parse_args()

    if args.mindc is not None:
        fuzz_loop.oracles.MINDC = args.mindc.resolve()
    if not fuzz_loop.oracles.MINDC.exists():
        print(f"ERROR: mindc not found at {fuzz_loop.oracles.MINDC}", file=sys.stderr)
        return 2

    if args.self_test:
        return self_test(fuzz_loop.oracles.MINDC)

    if not args.check:
        return generate(args.out)

    # --check: regenerate fresh and diff against the committed dir.
    import tempfile

    committed = args.out
    tmp = Path(tempfile.mkdtemp(prefix="mindfuzz_ci_batch_"))
    rc = generate(tmp)
    if rc != 0:
        return rc
    cm = (committed / "manifest.tsv").read_text() if (committed / "manifest.tsv").exists() else ""
    nm = (tmp / "manifest.tsv").read_text() if (tmp / "manifest.tsv").exists() else ""
    if cm != nm:
        print("!! ci_batch --check FAILED: staging manifest drifted.", file=sys.stderr)
        print(f"  committed:\n{cm}\n  regenerated:\n{nm}", file=sys.stderr)
        return 1
    print("[ci_batch] --check OK: regenerated staging byte-matches committed manifest.")
    return 0


# ---- self-test --------------------------------------------------------------
def self_test(mindc: Path) -> int:
    """Each guard against program text, shown with harmless values. `mindc` must
    be able to emit a shared library."""
    import contextlib
    import io
    import os
    import subprocess
    import tempfile
    import types

    import mutate
    import oracles

    oracles.MINDC = mindc.resolve()
    work = Path(tempfile.mkdtemp(prefix="mindfuzz_selftest_"))
    ran, failed = [], []

    def check(name, fn):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                why = fn()
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        ran.append(name)
        failed.extend([name] if why else [])
        print(f"  {'FAIL' if why else 'PASS'} {name}" + (f": {why}" if why else ""))

    def build(stem, text):
        src, so = work / f"{stem}.mind", work / f"{stem}.so"
        src.write_text(text)
        ok, detail = oracles.compile_so(src, so)
        if not ok:
            raise RuntimeError(f"the test program does not compile: {detail}")
        return src, so

    def mutator_call():
        seen = {}

        def fake(argv, **kw):
            held = os.listdir(kw["cwd"]) if kw.get("cwd") else None
            seen.update(kw, argv=list(argv), held=held)
            return types.SimpleNamespace(returncode=1, stdout="")

        key = os.environ.get("ANTHROPIC_API_KEY")
        # The whole module of the mutator is replaced, so no real start can be reached.
        mutate.subprocess = types.SimpleNamespace(run=fake, TimeoutExpired=subprocess.TimeoutExpired)
        os.environ["ANTHROPIC_API_KEY"] = "test"
        try:
            mutate.llm_mutate("PROGRAM-MARK", "noop")
        finally:
            mutate.subprocess = subprocess
            os.environ.pop("ANTHROPIC_API_KEY")
            if key is not None:
                os.environ["ANTHROPIC_API_KEY"] = key
        argv = seen["argv"]
        for flag, value in (("--tools", ""), ("--setting-sources", ""),
                            ("--settings", "{}"), ("--max-turns", "1")):
            if flag not in argv or argv[argv.index(flag) + 1] != value:
                return f"the call has no {flag} {value!r}"
        if "--strict-mcp-config" not in argv:
            return "the call loads servers of the user"
        if any("PROGRAM-MARK" in a for a in argv):
            return "the program text is in the argument list"
        if "PROGRAM-MARK" not in (seen.get("input") or ""):
            return "the prompt is not on stdin"
        if seen["held"] != []:
            return "the call does not run in an empty folder"
        if "ANTHROPIC_API_KEY" in seen.get("env", os.environ):
            return "the key is passed on"
        return ""

    def mirror_text():
        body = "pub fn f(a: i64) -> i64 {\n    return a;\n}\n"
        for stem, expr, want in (("plain", "a if a < 0 else a + sum(0 for i in range(3))",
                                  ("reference", True)),
                                 ("list", "[a][0]", ("mirror", False))):
            src, so = build(stem, f"// MINDFUZZ-ORACLE-PURE: {expr}\n{body}")
            v = oracles.oracle_reference(so, src=src)
            if (v.name, v.ok) != want:
                return f"mirror {expr!r} gave {v.name} ok={v.ok}: {v.detail[:120]}"
        return ""

    def seed_mirrors():
        seen = 0
        for seed in sorted((HERE / "seeds").glob("*.mind")):
            if oracles._read_pure_oracle(seed) is None:
                continue
            src, so = build(f"seed_{seed.stem}", seed.read_text())
            v = oracles.oracle_reference(so, src=src)
            if (v.name, v.ok) != ("reference", True):
                return f"{seed.name}: {v.detail[:160]}"
            seen += 1
        return "" if seen else "no seed with a mirror was read"

    def endless_program():
        src, so = build("endless", "pub fn f(a: i64) -> i64 {\n    let mut i: i64 = 0;\n"
                                   "    while i < 1 { i = i * 1; }\n    return a;\n}\n")
        code = ("import sys, oracles\nfrom pathlib import Path\noracles.CALL_LIMIT_S = 3\n"
                "v = oracles.cross_substrate_hook(Path(sys.argv[1]), Path(sys.argv[2]))\n"
                "print(v.name, v.ok)")
        try:
            p = subprocess.run([sys.executable, "-c", code, str(src), str(so)],
                               cwd=HERE, capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            return "the fuzzer process did not come back"
        return "" if p.stdout.split() == ["execute", "False"] else f"got {p.stdout!r}"

    def stopped_program():
        _, so = build("stop", "pub fn f(a: i64) -> i64 {\n    return a;\n}\n")
        try:
            oracles.call_compiled(so, "abort", [[]])  # the C library's own stop
        except oracles.RunFailure:
            return ""
        return "a stopped process was not reported"

    def broken_toolchain():
        real, real_run = oracles.compile_so, oracles._run
        oracles.compile_so = lambda src, so: (False, "no tool")
        oracles._run = lambda args: types.SimpleNamespace(returncode=1, stdout="", stderr="")
        try:
            rc = fuzz_loop.run(HERE / "seeds" / "scalar_arith.mind", 1, False,
                               HERE / "mutations.txt")
            sanity = fuzz_loop.inject_fault()
        finally:
            oracles.compile_so, oracles._run = real, real_run
        if rc == 0:
            return "a seed that does not compile gave status 0"
        return "" if sanity else "the sanity run gave status 0 with no toolchain"

    def out_folder():
        real = fuzz_loop.run
        fuzz_loop.run = lambda *a, **k: 0
        try:
            other = Path(tempfile.mkdtemp(dir=work))
            (other / "keep.txt").write_text("kept")
            staged = Path(tempfile.mkdtemp(dir=work))
            (staged / "manifest.tsv").write_text("")
            (staged / "old.mind").write_text("")
            refused, allowed = generate(other), generate(staged)
        finally:
            fuzz_loop.run = real
        if refused == 0 or not (other / "keep.txt").exists():
            return "a folder that is not a staging folder was removed"
        return "" if allowed == 0 else "a staging folder was refused"

    for fn in (mutator_call, mirror_text, seed_mirrors, endless_program,
               stopped_program, broken_toolchain, out_folder):
        check(fn.__name__, fn)
    shutil.rmtree(work, ignore_errors=True)
    print(f"[ci_batch] self-test: ran={len(ran)} failed={len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
