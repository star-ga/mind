#!/usr/bin/env python3
"""Mutation cases of the close-out release limits, called by scripts/test_gate_wiring.py.

Each lint case changes a scratch copy of the wiring and expects the lint to turn RED for the named reason; a
mutation whose anchor is absent changes nothing, the lint stays green, and the case fails (it can not pass by
accident). The two script cases run the real script against a stub: `cargo` for scripts/pqc_hybrid_ci.sh, a plain
file for the compiler hash line of scripts/run_gate.py.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from check_gate_wiring_release import FLOOR_PINS, PIN_FILES, RESIDUE_SKIP, read, unit_span  # the floors and the pinned files are not copied

ROOT = Path(__file__).resolve().parents[1]
CI = ".github/workflows/ci.yml"
CONF_STEP = "      - name: Build mindc (the feature set of the v0.10.4 release binary)"
GATE_STEP = ("MINDC_BIN=$MINDC_REL/mindc \\\n"
             f"            python3 scripts/run_gate.py --min-asserted {FLOOR_PINS[('lang_conformance_gate.py', '')]} "
             "examples/mindc_mind/lang_conformance_gate.py")
# The value a later step gets: $MINDC_REL is empty in the step that writes it, so the export spells the path out.
BAD_EXPORT = 'echo "MINDC_BIN=$MINDC_REL/mindc" >> "$GITHUB_ENV"\n'
GOOD_EXPORT = 'echo "MINDC_BIN=$RUNNER_TEMP/mindc-rel/mindc" >> "$GITHUB_ENV"\n'
WRITABLE_EXPORT = 'echo "MINDC_BIN=$RUNNER_TEMP/mindc-rel-target/release/mindc" >> "$GITHUB_ENV"\n'
NEW_CALL = "      run: python3 scripts/run_gate.py --min-asserted 1 --timeout 3600 examples/mindc_mind/new_gate.py\n"


def _edit(rel: str, fn):
    def mutate(d: Path) -> None:
        p = d / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(fn(read(p) if p.exists() else "").encode("utf-8"))
    return mutate


def _raw(mutate):
    """A mutation that keeps the pin rows as they are (the case tests the pin itself)."""
    mutate.raw = True
    return mutate


def set_pins(d: Path) -> None:
    """The row of each pinned file of the scratch tree is set to the sha256 of the bytes that the scratch holds."""
    tsv, out = d / "scripts/release_pins.tsv", []
    for ln in read(tsv).split("\n"):
        row = ln.split("\t")
        if row[0] == "pin" and len(row) == 6 and (d / row[1]).is_file():
            row[3] = hashlib.sha256((d / row[1]).read_bytes()).hexdigest()
        out.append("\t".join(row))
    tsv.write_bytes("\n".join(out).encode("utf-8"))


def mutate_and_pin(d: Path, mutate) -> None:
    """ONE helper for every case of test_gate_wiring.py: the mutation, then the pin rows set, unless the case is `_raw`.
    So no case goes red for the pin only, and each case asserts its own reason line."""
    mutate(d)
    if not getattr(mutate, "raw", False):
        set_pins(d)


def _sub(old: str, new: str):
    return lambda s: s.replace(old, new, 1)


def _conformance_default_features(s: str) -> str:
    """The conformance job builds with the default features; the word `autodiff` stays in its comment."""
    i = s.find(CONF_STEP)
    j = s.find('evidence-slhdsa"', i) + len('evidence-slhdsa"') if i >= 0 else -1
    k = s.rfind(" \\\n", i, j) if j > 0 else -1
    return s if k < 0 else s[:k] + s[j:]


def _floor_down(script: str, flag: str, count: int):
    """ci.yml with the floor of one gate call one below its measured count (a stale floor stays green in the gate)."""
    tail = re.escape(" " + flag) if flag else "(?! --self-test)"
    pat = re.compile(rf"--min-asserted {count}( examples/mindc_mind/{re.escape(script)}{tail})")
    return lambda s: pat.sub(lambda m: f"--min-asserted {count - 1}{m.group(1)}", s, count=1)


def _drop_stub_file(d: Path) -> None:
    (d / "scratch_harness" / "h0000.py").unlink()
    subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)


def release_cases(case) -> None:
    """`case(label, mutate, expect_nonzero, expect_in)` of test_gate_wiring.py."""
    for label, rel, edit, want in (
            ("ci.yml above its line limit", CI, lambda s: s + "#\n", "release limits: .github/workflows/ci.yml has"),
            ("a conformance gate part above 400 lines", "examples/mindc_mind/_lang_conformance_x.py", lambda s: "#\n" * 401, "split it into parts"),
            ("programs_0105.txt above its measured line limit", "tests/fixtures/native_lane_string_rows/programs_0105.txt", lambda s: "\n" * 656,
             "programs_0105.txt has"),
            ("scripts/check_gate_wiring.py above its measured line limit", "scripts/check_gate_wiring.py", lambda s: s + "#\n",
             "release limits: scripts/check_gate_wiring.py has"),
            ("native_lane_value_shapes_smoke.py above its measured line limit", "examples/mindc_mind/native_lane_value_shapes_smoke.py",
             lambda s: s + "#\n", "release limits: examples/mindc_mind/native_lane_value_shapes_smoke.py has"),
            ("programs.txt one line above its measured limit", "tests/fixtures/native_lane_string_rows/programs.txt",
             lambda s: "\n" * 3892, "programs.txt has 3892 lines"),
            ("identity_coverage.toml one line above its measured limit", "docs/identity_coverage.toml", lambda s: "\n" * 418,
             "identity_coverage.toml has 418 lines"),
            ("check_gate_wiring_release.py one line above its measured limit", "scripts/check_gate_wiring_release.py",
             lambda s: s + "#\n", "release limits: scripts/check_gate_wiring_release.py has"),
            ("a new gate call with a --timeout above 900 s", CI, lambda s: s + NEW_CALL, "run it as shards"),
            ("MIND_GATE_TIMEOUT in ci.yml", CI, lambda s: s + "      run: MIND_GATE_TIMEOUT=1800 python3 scripts/run_gate.py x.py\n", "MIND_GATE_TIMEOUT"),
            ("the conformance job without its ran=2 pin", CI, _sub('ran=2 "*) ;;', 'ran= "*) ;;'), "pin ran=2"),
            ("the conformance ran=2 pin only in a comment", CI, _sub('            *"ran=2 "*) ;;', '            # *"ran=2 "*) ;;'),
             "pin ran=2"),
            ("the conformance job builds with the default features (autodiff stays in a comment)", CI,
             _conformance_default_features, "conformance job must build the feature set of the release binary"),
            ("the self-host job reading mindc from target/", CI, _sub('"$MINDC_REL/mindc" build --backend mlir --release',
                                                                      'target/release/mindc build --backend mlir --release'),
             "use MINDC_REL"),
            ("the self-host build step not exporting MINDC_BIN", CI, _sub(GOOD_EXPORT, ""),
             "must export MINDC_BIN"),
            ("a self-host gate step naming a compiler outside MINDC_REL", CI, _sub(GATE_STEP, GATE_STEP.replace(
                "$MINDC_REL/mindc", "/tmp/other/mindc", 1)), "outside $MINDC_REL")):
        case(f"{label} -> RED", _edit(rel, edit), True, want)
    case("the MINDC_BIN export written with RUNNER_TEMP (the value a later step gets) -> PASS",
         _edit(CI, _sub(BAD_EXPORT, GOOD_EXPORT)), False)
    case("the MINDC_BIN export reading MINDC_REL, which the same step writes (empty there) -> RED",
         _edit(CI, _sub(GOOD_EXPORT, BAD_EXPORT)), True, "empty in later steps")
    case("the MINDC_BIN export naming the writable target folder -> RED", _edit(CI, _sub(GOOD_EXPORT, WRITABLE_EXPORT)), True,
         "must be $RUNNER_TEMP/mindc-rel/mindc")
    for (script, flag), count in FLOOR_PINS.items():
        case(f"the floor of {script} {flag} one below its measured count {count} -> RED",
             _edit(CI, _floor_down(script, flag, count)), True, f"measured count {count}")
    case("a pinned gate call that ci.yml no longer holds -> RED", _edit(CI, _sub(
        "examples/mindc_mind/native_canary_gate.py --self-test", "examples/mindc_mind/native_canary_gate.py --list")), True,
         "ci.yml has no gate call of native_canary_gate.py --self-test")
    case("a harness ceiling above the tracked count (stale) -> RED", _drop_stub_file, True, "below the recorded ceiling")
    shard_cases(case)


def _sub_all(old: str, new: str):
    return lambda s: s.replace(old, new)


SEED_STEP_USES = "        uses: ./.github/actions/seed-ledger\n"
SEED_ENV = "        env:\n          MINDC_BIN: {}\n"
INSTALL = 'install -m 0555 "$RUNNER_TEMP"/mindc-rel-target'
HASH_STEP = 'run: sha256sum --check "$RUNNER_TEMP/mindc-rel.sha256"'


def _drop_hash_step(s: str) -> str:
    i = s.find("      - name: Release mindc is the file that the build step copied")
    return s if i < 0 else s[:i] + s[s.find("\n\n", i) + 1:]


def shard_cases(case) -> None:
    """Shard floors and the shard set (the floors of the shards sum to the whole run), a compiler named in a YAML `env:` key,
    the read-only copy and its hash check, and the timings that ci.yml comments state (they come from the record)."""
    for label, edit, want in (
            ("the 3 value-shape floors 198, 197, 197 -> 100 (sum 300 is below the 592 of the whole run)",
             lambda s: _sub_all("--min-asserted 197", "--min-asserted 100")(_sub_all("--min-asserted 198", "--min-asserted 100")(s)), "shard floors sum to 300"),
            ("the pqc shard floors 1 -> 0 (sum 0 is below the 2 of the whole run)", _sub_all("--min-asserted 1 scripts/pqc_hybrid_ci.sh",
                                                                                              "--min-asserted 0 scripts/pqc_hybrid_ci.sh"), "shard floors sum to 0"),
            ("value-shape shard 3/3 -> 1/3 (a third of the rows never runs)", _sub("--shard 3/3", "--shard 1/3"), "must run each shard"),
            ("pqc shard 2/2 -> 1/2 (the second control never runs)", _sub("scripts/pqc_hybrid_ci.sh 2/2", "scripts/pqc_hybrid_ci.sh 1/2"),
             "must run each shard"),
            ("value-shape shards 3 -> 4 of a different split", _sub_all("/3 \\", "/4 \\"), "must run each shard"),
            ("a self-host step with a YAML env key MINDC_BIN outside MINDC_REL", _sub(SEED_STEP_USES, SEED_STEP_USES + SEED_ENV.format("/opt/other/mindc")),
             "outside $MINDC_REL: /opt/other/mindc"),
            ("a self-host step with a YAML env key MINDC outside MINDC_REL (quoted)", _sub(SEED_STEP_USES, SEED_STEP_USES + SEED_ENV.format(
                '"/opt/other/mindc"').replace("MINDC_BIN", "MINDC")), "outside $MINDC_REL: /opt/other/mindc"),
            ("a self-host step with a YAML env key MINDC_BIN in target/", _sub(SEED_STEP_USES, SEED_STEP_USES + SEED_ENV.format(
                "${{ github.workspace }}/target/release/mindc")), "outside $MINDC_REL"),
            ("the read-only copy replaced by cp", _sub(INSTALL, 'cp "$RUNNER_TEMP"/mindc-rel-target'), "read-only copy"),
            ("the copy mode 0555 -> 0755 (writable)", _sub(INSTALL, INSTALL.replace("0555", "0755")), "read-only copy"),
            ("the hash check step removed", _drop_hash_step, "hash check must be the last step"),
            ("the hash check without --check (it prints, it compares nothing)", _sub(HASH_STEP, 'run: sha256sum "$RUNNER_TEMP/mindc-rel.sha256"'),
             "hash check must be the last step"),
            ("a step after the hash check", _sub(HASH_STEP, HASH_STEP + "\n\n      - name: A gate after the hash check\n        run: echo late"),
             "hash check must be the last step"),
            ("the hash record not written by the build step", _sub('| tee "$RUNNER_TEMP/mindc-rel.sha256"', ""), "hash of the copy"),
            ("the value-shape comment back to a quiet host", _sub("307 s on s1", "307 s on a quiet host"), "quiet host"),
            ("the pqc comment time 395 s -> 394 s (not in the record)", _sub("395 s on s1", "394 s on s1"), "is not in the record")):
        case(f"{label} -> RED", _edit(CI, edit), True, want)
    # The line limit is the measured count: a probe that adds lines drops the same number of empty `#` lines of the header.
    case("the YAML env key MINDC_BIN written from MINDC_REL (a reference outside the token table) -> RED", _edit(CI, lambda s: _hold(
        s.replace(SEED_STEP_USES, SEED_STEP_USES + SEED_ENV.format("${{ env.MINDC_REL }}/mindc"), 1), 2)), True, "outside the token table")
    guard_cases(case)


def _hold(text: str, n: int) -> str:
    """The text with n empty `#` lines of the header dropped: the line count of ci.yml is held at its limit."""
    return text.replace("\n#\n", "\n", n)


def _all(*mutations):
    return lambda d: [m(d) for m in mutations]


HASH_UNIT = RESIDUE_SKIP[2]
MINDC_LINE = "          MINDC_BIN=$MINDC_REL/mindc \\\n"  # the first gate step that names the copy, as one line of a run block
PROBES_TSV = ROOT / "scripts/release_probes.tsv"


def _probes() -> list[tuple[str, str, str, str, int, str]]:
    """The probe list (file, old text that occurs once, new text, lines added, reason with the row set): data, not code."""
    un = lambda t: t.replace("<NL>", "\n").replace("<CR>", "\r").replace("<TAB>", "\t").replace("<BS>", "\\")
    rows = [ln.split("\t") for ln in read(PROBES_TSV).split("\n") if ln and not ln.startswith("#")]
    return [(r[0], r[1], un(r[2]), un(r[3]), int(r[4]), r[5]) for r in rows]


def _probe(rel: str, old: str, new: str, added: int):
    """The text with `old` (which occurs once, else the case is vacuous) replaced; ci.yml keeps its line count."""
    def edit(text: str) -> str:
        assert text.count(old) == 1, f"the anchor of the probe occurs {text.count(old)} times in {rel}: {old[:60]!r}"
        return _hold(text.replace(old, new, 1), added) if rel == CI else text.replace(old, new, 1)
    return edit


def _by_label(prefix: str):
    """The edit of the probe whose label starts with `prefix`."""
    return next(_probe(rel, old, new, n) for label, rel, old, new, n, _ in _probes() if label.startswith(prefix))


def guard_cases(case) -> None:
    """The text guards of rule R-GUARD (PIN, SUBSET, RESIDUE): the probe list (each red by the pin, and by its own
    reason with the row set), 3 byte edits of each pinned file, the pin rows, and one mutant for each tool."""
    for label, rel, old, new, added, why in _probes():
        edit = _probe(rel, old, new, added)
        case(f"{label}, pin row kept -> RED", _raw(_edit(rel, edit)), True, f"pinned file {rel} is not the pinned text")
        if why:
            case(f"{label}, pin row set -> RED", _edit(rel, edit), True, why)
    for rel in PIN_FILES:
        for what, fn in (("the first byte", lambda s: ("x" if s[0] != "x" else "y") + s[1:]),
                         ("the last byte", lambda s: s[:-1] + ("x" if s[-1] != "x" else "y")), ("one byte added at the end", lambda s: s + " ")):
            case(f"a change of {what} of {rel} -> RED", _raw(_edit(rel, fn)), True, f"pinned file {rel} is not the pinned text")
    pins = {r[1]: r[3] for r in (ln.split("\t") for ln in read(ROOT / "scripts/release_pins.tsv").split("\n")) if r[0] == "pin"}
    for rel in PIN_FILES:  # a file that is gone: the pin line names it, no traceback comes first
        case(f"{rel} removed -> RED", _raw(lambda d, rel=rel: (d / rel).unlink()), True,
             f"pinned file {rel} is not the pinned text (pin {pins[rel][:12]}, bytes missing)")
    row = lambda s: s[s.index("pin\t"):s.index("\n", s.index("pin\t")) + 1]
    for label, fn in (("removed", lambda s: s.replace(row(s), "", 1)), ("written twice", lambda s: s.replace(row(s), row(s) * 2, 1))):
        case(f"one pin row {label} -> RED", _raw(_edit("scripts/release_pins.tsv", fn)), True, "the pin rows are not exactly the 10 files")
    case("a name before = with the quoted reference (a token of the table) -> PASS",
         _edit(CI, _sub(MINDC_LINE, '          MINDC_BIN="$MINDC_REL/mindc" \\\n')), False)
    # One mutant per tool: the check is removed, and the probe that only this tool reads is no longer red (the RED cases above kill it).
    rel, seed = "scripts/check_gate_wiring_release.py", SEED_STEP_USES
    plain = _edit(CI, lambda s: _hold(s.replace(seed, seed + "        env: { X: 1 }\n", 1), 1))
    for tool, old, new, probe, raw in (("PIN", "if got != sha:", "if False:", _by_label("2a"), True), ("SUBSET", "subset_problems(part)", "[]", None, False),
                                      ("RESIDUE", "check_residue(lines, job, [sp for sp in spans if sp], tokens, failures)", "pass",
                                       _by_label("a reference $MINDC_REL/mindc2"), False)):
        mutate = _all(_edit(rel, _sub(old, new)), _edit(CI, probe) if probe else plain)
        case(f"the {tool} check removed: its probe is not red (the mutant is killed by the RED cases)", _raw(mutate) if raw else mutate, False)
    case("SUBSET alone reads env: { X: 1 } (no guarded word) -> RED", plain, True, "unreadable form")


def read_case(failures: list[str]) -> None:
    """`read` gives the bytes as characters: CR LF and a lone CR stay (`read_text` turns both into LF)."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "f"
        p.write_bytes(b"a\r\nb\rc\n")
        ok = read(p) == "a\r\nb\rc\n"
        print(f"  [{'ok' if ok else 'FAIL'}] read() keeps CR LF and a lone CR of the 7 bytes a CR LF b CR c LF")
        if not ok:
            failures.append(f"read() gave {read(p)!r}")


# A cargo that refuses a second TESTNAME as the real one does, lists the two pqc tests, and runs the libtest filters.
CARGO_STUB = """#!{py}
import sys
args = sys.argv[1:]
cut = args.index("--") if "--" in args else len(args)
before, after = args[:cut], args[cut + 1:]
names = ["ir::compact::v3::evidence::tests::pqc_hybrid_non_degradable",
         "ir::compact::v3::evidence::tests::pqc_hybrid_valid_and_byte_identical"]
positional, skip = [], False
for a in before[1:]:
    if skip:
        skip = False
    elif a in ("--features", "--color"):
        skip = True
    elif not a.startswith("-"):
        positional.append(a)
if len(positional) > 1:
    print(f"error: unexpected argument '{{positional[1]}}' found")
    sys.exit(1)
if "--list" in after:
    print("\\n".join(n + ": test" for n in names))
    sys.exit(0)
filters = positional + [a for a in after if not a.startswith("-")]
ran = [n for n in names if n in filters]
for n in ran:
    print(f"test {{n}} ... ok")
print(f"test result: ok. {{len(ran)}} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s")
"""


def _shard_run(bin_dir: Path, arg: str | None) -> tuple[int, str]:
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    proc = subprocess.run(["bash", str(ROOT / "scripts/pqc_hybrid_ci.sh"), *([arg] if arg else [])], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr


def hash_step_cases(failures: list[str]) -> None:
    """Probe 2d, judged by a run: the text of the last step of the self-host job runs in a scratch RUNNER_TEMP that holds a copy made
    like the build step makes it (`install -m 0555`, the hash record). It gives 0 for the copy, and a status other than 0 after a
    `chmod 0755` of `mindc` or of `mind` (the mode), and after a change of the bytes (the hash)."""
    lines = (ROOT / CI).read_text(encoding="utf-8").split("\n")
    a, b = unit_span(lines, HASH_UNIT)
    run = next(ln for ln in lines[a:b] if ln.strip().startswith("run: ")).strip()[len("run: "):]
    for label, tamper, want_zero in (("the copy as the build step made it", lambda rel: None, True),
                                     ("chmod 0755 of mindc after install -m 0555", lambda rel: (rel / "mindc").chmod(0o755), False),
                                     ("chmod 0755 of mind after install -m 0555", lambda rel: (rel / "mind").chmod(0o755), False),
                                     ("the bytes of mindc changed, the mode kept", lambda rel: (_rewrite(rel / "mindc")), False)):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            src = tmp / "mindc-rel-target" / "release"
            src.mkdir(parents=True)
            for name in ("mindc", "mind"):
                (src / name).write_bytes(f"a {name} binary\n".encode())
            rel = tmp / "mindc-rel"
            subprocess.run(["install", "-d", str(rel)], check=True)
            subprocess.run(["install", "-m", "0555", str(src / "mindc"), str(src / "mind"), f"{rel}/"], check=True)
            record = "".join(f"{hashlib.sha256((rel / n).read_bytes()).hexdigest()}  {rel / n}\n" for n in ("mindc", "mind"))
            (tmp / "mindc-rel.sha256").write_text(record, encoding="utf-8")
            tamper(rel)
            proc = subprocess.run(["bash", "-e", "-c", run], env=dict(os.environ, RUNNER_TEMP=td), capture_output=True, text=True)
            ok = (proc.returncode == 0) == want_zero
            print(f"  [{'ok' if ok else 'FAIL'}] last step of the self-host job, {label}: exit={proc.returncode}, want {'0' if want_zero else 'not 0'}")
            if not ok:
                failures.append(f"hash step run, {label}: exit={proc.returncode}\n{(proc.stdout + proc.stderr)[-400:]}")


def _rewrite(path: Path) -> None:
    mode = path.stat().st_mode
    path.chmod(0o755)
    path.write_bytes(b"another binary\n")
    path.chmod(mode)


def script_cases(failures: list[str]) -> None:
    """The pqc shard script against a stub cargo, the compiler hash line of run_gate.py and the hash step of the self-host job."""
    read_case(failures)
    hash_step_cases(failures)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "bin").mkdir()
        cargo = d / "bin" / "cargo"
        cargo.write_text(CARGO_STUB.format(py=sys.executable), encoding="utf-8")
        cargo.chmod(0o755)
        for arg, want_rc, want in ((None, 0, "executed=2 shard=1/1"), ("1/1", 0, "executed=2 shard=1/1"),
                                   ("1/2", 0, "executed=1 shard=1/2"), ("2/2", 0, "executed=1 shard=2/2"),
                                   ("3/3", 2, "selects no test"), ("0/2", 2, "is not K/N"), ("2/1", 2, "is not K/N"),
                                   ("x", 2, "is not K/N")):
            rc, out = _shard_run(d / "bin", arg)
            ok = rc == want_rc and want in out
            print(f"  [{'ok' if ok else 'FAIL'}] pqc_hybrid_ci.sh {arg or '(no argument)'}: exit={rc}, want {want_rc} and {want!r}")
            if not ok:
                failures.append(f"pqc_hybrid_ci.sh {arg}: exit={rc}\n{out.rstrip()[-600:]}")
        gate, comp = d / "g.py", d / "mindc"
        gate.write_text("assert True\n", encoding="utf-8")
        comp.write_bytes(b"a compiler under test\n")
        comp.chmod(0o755)
        sha = hashlib.sha256(comp.read_bytes()).hexdigest()
        clean = {k: v for k, v in os.environ.items() if k not in ("MINDC", "MINDC_BIN", "MINDC_SO", "MINDC_NATIVE_ELF")}
        for var in ("MINDC_BIN", "MINDC", None):
            proc = subprocess.run([sys.executable, str(ROOT / "scripts/run_gate.py"), str(gate)], cwd=ROOT, capture_output=True,
                                  text=True, env=dict(clean, **({var: str(comp)} if var else {})))
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("run_gate: MINDC")]
            want = [f"run_gate: {var}={comp} sha256={sha}"] if var else []
            ok = proc.returncode == 0 and lines == want
            print(f"  [{'ok' if ok else 'FAIL'}] run_gate.py names the compiler by hash: {var or 'no handle'}: exit={proc.returncode}")
            if not ok:
                failures.append(f"run_gate hash line for {var}: exit={proc.returncode} lines={lines!r} want={want!r}")
