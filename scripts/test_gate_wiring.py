#!/usr/bin/env python3
"""Regression test for scripts/check_gate_wiring.py.

Guards the hole that made the attribution gates advisory-only: they live in
.github/workflows/docs-claims.yml, which had no row in .github/required-ci-jobs.tsv,
so the release verifier only asked "is docs-claims not RED" -- and a workflow that
never ran is not red.  Deleting the commit-message step, or the manifest row,
weakened the release contract while every gate stayed green.

Each case below MUTATES a scratch copy of the wiring and asserts the lint goes
RED.  A mutation that does not turn the lint red is a lint that is not gating
that property, so the assertion is on the exit code, never on the prose.

Run: ``python3 scripts/test_gate_wiring.py`` (no third-party deps).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True
from test_release_limits import PIN_FILES, mutate_and_pin, release_cases, script_cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LINT = ROOT / "scripts" / "check_gate_wiring.py"


def lint_constant(name: str) -> int:
    """Read an integer constant OFF the lint source.

    Not re-typed here and not imported: a second copy of the number is the drift
    this repo keeps paying for, and importing the module would compile it into a
    __pycache__ the repo does not track.
    """
    # The ceiling carries an inline rationale; the executable assignment must stay a
    # top-level decimal literal, and rejecting the rationale would make every case vacuous.
    m = re.search(rf"^{name}\s*=\s*(\d+)(?:\s*#.*)?$",
                  LINT.read_text(encoding="utf-8"), re.MULTILINE)
    if not m:
        raise SystemExit(f"test_gate_wiring: {name} not found in {LINT.name} "
                         "-- the constant moved and this test would go vacuous")
    return int(m.group(1))


HARNESS_CEILING = lint_constant("HARNESS_CEILING")
CI_ROWS = len(re.findall(r"^ +[^#\n]*cargo test ", re.search(r"\n  build_test:\n(.*?)\n  \w+:\n", (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"), re.S)[1], re.M))  # the text of build_test, not the scanner under test

# Everything the lint reads, copied into a scratch git repo: a mutation never touches the working tree.
COPIED = (
    ".github/required-ci-jobs.tsv",
    ".github/workflows/docs-claims.yml", ".github/workflows/map-sdk.yml", ".github/workflows/cargo-deny.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/release.yml", ".github/workflows/release-build.yml",
    ".githooks/pre-commit",
    ".githooks/commit-msg",
    ".githooks/post-commit",
    ".githooks/post-merge",
    "scripts/check_no_ai_attribution.sh",
    "scripts/check_json_not_evidence.sh",
    "scripts/check_commit_messages.sh",
    "scripts/commit-msg-hook.sh",
    "scripts/anatomy-hook.sh",
    "scripts/check_gate_wiring.py",
    "scripts/check_gate_wiring_preflight.py",
    "scripts/check_gate_wiring_release.py", "scripts/release_pins.tsv", *PIN_FILES[1:],  # the 5 actions of the pin rows
    "scripts/preflight.sh",
    "scripts/workflow_scan.py",
    "examples/mindc_mind/_selfhost_identity.py",
    "examples/mindc_mind/_selfhost_string_rows.py",
    "examples/mindc_mind/_selfhost_sources.py",
    "examples/mindc_mind/native_lane_value_shapes_smoke.py",
)


def scratch(dst: Path) -> None:
    """A git index of just the wiring the lint inspects, over this repo's objects (the history baselines)."""
    subprocess.run(["git", "clone", "-q", "--shared", "--no-checkout", str(ROOT), str(dst)], check=True)
    for rel in COPIED:
        src = ROOT / rel
        if not src.is_file():
            raise SystemExit(f"test_gate_wiring: missing input {rel} -- cannot build a scratch tree")
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
    # The ratchet compares with `==`: fill the scratch up to the ceiling with plain files.
    room = dst / "scratch_harness"
    room.mkdir()
    for i in range(HARNESS_CEILING - sum(1 for rel in COPIED if rel.endswith((".py", ".sh")))):
        (room / f"h{i:04d}.py").write_text("# harness\n", encoding="utf-8")
    # `git ls-files` reads the INDEX, so staging is enough; no commit, no hooks.
    subprocess.run(["git", "add", "-A"], cwd=dst, check=True,
                   capture_output=True, text=True)


def run_lint(cwd: Path) -> tuple[int, str]:
    lint = cwd / "scripts/check_gate_wiring.py"
    if not lint.is_file():
        lint = LINT
    proc = subprocess.run(
        [sys.executable, str(lint)],
        cwd=cwd, capture_output=True, text=True,
    )
    return proc.returncode, (proc.stdout + proc.stderr)


def drop_step(text: str, marker: str) -> str:
    """Delete the `- name:` step block whose body contains `marker`.

    Steps are the 6-space `- name:` entries of a job; the block runs to the next
    one (or to the end of the step list).
    """
    lines = text.splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if ln.startswith("      - name:")]
    for n, i in enumerate(starts):
        end = starts[n + 1] if n + 1 < len(starts) else len(lines)
        if marker in "".join(lines[i:end]):
            return "".join(lines[:i] + lines[end:])
    raise SystemExit(f"test_gate_wiring: no step containing {marker!r} -- mutation is vacuous")


def drop_manifest_row(text: str, needle: str) -> str:
    kept = [ln for ln in text.splitlines(keepends=True) if needle not in ln]
    if len(kept) == len(text.splitlines(keepends=True)):
        raise SystemExit(f"test_gate_wiring: no manifest row matching {needle!r} -- mutation is vacuous")
    return "".join(kept)


# The commit-message range base of preflight.sh. The REAL resolver and the REAL
# step are cut out of the script and run in a temporary repository.
GIT_ENV = {k: v for k, v in os.environ.items() if k != "MIND_HYGIENE_BASE"}
GIT_ENV.update(GIT_AUTHOR_NAME="STARGA Inc", GIT_AUTHOR_EMAIL="noreply@star.ga",
               GIT_COMMITTER_NAME="STARGA Inc", GIT_COMMITTER_EMAIL="noreply@star.ga",
               GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
# Two string parts: no tracked file holds the whole trailer text, which the hygiene scans refuse.
CREDIT = "\n\nCo-authored" "-by: Pat Example <pat@example.invalid>"
EMPTY_LINE = "commit-message range is empty: HEAD is on every base candidate"
ALL_MISSES = ("refs/heads/main absent; refs/remotes/origin/main absent; "
              "MIND_HYGIENE_BASE unset")
# (key, verdict, main, origin/main, MIND_HYGIENE_BASE, credit on c2, want).
# HEAD is c2 in every case. c1 is its parent. c3 is a commit on a side line off c1.
# want = (base commit, scanned count, range empty, text of the failure).
HYGIENE_CASES = (
    ("on-main", "HEAD is local main, origin/main is the parent: the base is the parent",
     "c2", "c1", None, False, ("c1", 1, False, None)),
    ("on-main-credit", "HEAD is local main, origin/main is the parent: a credit on main is refused",
     "c2", "c1", None, True, ("c1", None, False, "commit-message gate FAILED")),
    ("on-both", "HEAD is local main and origin/main: the range is empty and says so",
     "c2", "c2", None, False, ("c2", 0, True, None)),
    ("on-main-only", "HEAD is local main, origin/main is absent: the range is empty and says so",
     "c2", None, None, False, ("c2", 0, True, None)),
    ("on-origin", "HEAD is origin/main, MIND_HYGIENE_BASE is the parent: the base is the parent",
     None, "c2", "c1", False, ("c1", 1, False, None)),
    ("on-env", "HEAD is MIND_HYGIENE_BASE alone: the range is empty and says so",
     None, None, "c2", False, ("c2", 0, True, None)),
    ("ahead", "main is behind HEAD: the base is main",
     "c1", None, None, False, ("c1", 1, False, None)),
    ("diverged", "main diverged from HEAD: the base is main",
     "c3", None, None, False, ("c3", 1, False, None)),
    ("no-candidate", "no candidate resolves: the gate fails and names all three misses",
     None, None, None, False, (None, None, False, ALL_MISSES)),
    ("env-not-commit", "MIND_HYGIENE_BASE is not a commit: the gate fails and names it",
     None, None, "no-such-ref", False,
     (None, None, False, "MIND_HYGIENE_BASE=no-such-ref not a commit")),
)
RES_FN = "resolve_hygiene_base() {"
SKIP = 'git merge-base --is-ancestor HEAD "${cand}" 2>/dev/null && continue'
# (name, anchor, replacement, keys that must go red)
HYGIENE_MUTANTS = (
    ("skip removed", SKIP, ":", ("on-main", "on-both", "on-origin", "on-env")),
    ("skip always", SKIP, "continue", ("ahead", "diverged")),
    ("skip reversed", SKIP, SKIP.replace('HEAD "${cand}"', '"${cand}" HEAD'), ("on-main", "ahead")),
    ("empty range is a miss", 'if [ "${resolved}" = 1 ]; then', "if false; then",
     ("on-both", "on-main-only", "on-env")),
    ("resolved not recorded", "    resolved=1\n", "    resolved=0\n", ("on-both", "on-main-only", "on-env")),
    ("empty range not said", f'echo "{EMPTY_LINE}"', ":", ("on-both", "on-main-only", "on-env")),
    ("no candidate passes", '"${tries#; }" >&2\n  return 1', '"${tries#; }" >&2\n  return 0',
     ("no-candidate", "env-not-commit")),
    ("miss not named", 'tries="${tries}; ${name} ${miss}"', 'tries="${tries}; miss"',
     ("no-candidate", "env-not-commit")),
)


def git(d: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=d, env=GIT_ENV, check=True,
                          capture_output=True, text=True).stdout.strip()


def build_hygiene_repo(d: Path, main, origin, credit: bool) -> dict[str, str]:
    """HEAD is c2 on branch topic; main and origin/main sit where the case says."""
    def commit(msg: str) -> str:
        git(d, "commit", "-q", "--allow-empty", "-m", msg)
        return git(d, "rev-parse", "HEAD")
    git(d, "init", "-q", "-b", "topic")
    c = {"c1": commit("feat: one")}
    git(d, "checkout", "-q", "-b", "side")
    c["c3"] = commit("feat: side")
    git(d, "checkout", "-q", "topic")
    c["c2"] = commit("feat: two" + (CREDIT if credit else ""))
    for ref, at in (("refs/heads/main", main), ("refs/remotes/origin/main", origin)):
        if at:
            git(d, "update-ref", ref, c[at])
    for rel in ("check_commit_messages.sh", "ai_attribution_patterns.sh"):
        (d / "scripts").mkdir(exist_ok=True)
        shutil.copy2(ROOT / "scripts" / rel, d / "scripts" / rel)
    return c


def hygiene_script(text: str) -> str:
    """The resolver and the commit-message step of preflight.sh, ready to run."""
    start = text.index(RES_FN)
    fn = text[start:text.index("\n}\n", start) + 3]
    at = text.index('step "commit-message hygiene')
    step = text[at:text.index("# --- git-level SDLC gates", at)]
    err = "hygiene_err=/tmp/preflight-hygiene-base.err"
    if err not in step:
        raise SystemExit(f"test_gate_wiring: {err!r} moved out of the commit-message step")
    return ("set -uo pipefail\nfail=0\nstep() { :; }\nbad() { printf 'FAIL: %s\\n' \"$*\"; fail=1; }\n"
            + fn + step.replace(err, 'hygiene_err="${HYGIENE_ERR}"') + '\nexit "$fail"\n')


def hygiene_problem(script: str, d: Path, c: dict[str, str], env_base, want) -> str:
    """Run the script in repo d; return why its output differs from `want`, or ''."""
    base, scanned, empty, failure = want
    env = dict(GIT_ENV, HYGIENE_ERR=str(d / ".git" / "hygiene.err"))
    if env_base:
        env["MIND_HYGIENE_BASE"] = c.get(env_base, env_base)
    run = subprocess.run(["bash", "-c", script], cwd=d, env=env, capture_output=True,
                         text=True, timeout=60)
    out = run.stdout + run.stderr
    if (failure is None) != (run.returncode == 0 and "FAIL:" not in out):
        return f"exit={run.returncode}, expected {'a pass' if failure is None else 'a failure'}: {out.strip()[-300:]}"
    if failure is not None and failure not in out:
        return f"the failure does not name {failure!r}: {out.strip()[-300:]}"
    if (EMPTY_LINE in out) != empty:
        return f"empty-range line {'missing' if empty else 'printed'}: {out.strip()[-300:]}"
    got = re.findall(r"^commit-message base: (.+)$", out, re.MULTILINE)
    if base is not None and (len(got) != 1 or git(d, "rev-parse", got[0]) != c[base]):
        return f"range base {got}, expected {base} = {c[base][:12]}"
    seen = re.findall(r"^commit-message gate: scanned (\d+) commits", out, re.MULTILINE)
    if scanned is not None and seen != [str(scanned)]:
        return f"scanned {seen}, expected {scanned}"
    return ""


def main() -> int:
    failures: list[str] = []

    def case(label: str, mutate, expect_nonzero: bool,
             expect_in: str | None = None) -> None:
        """One mutation, one verdict. expect_in pins the reason, not only the exit."""
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            scratch(d)
            if mutate is not None:
                mutate_and_pin(d, mutate)  # the mutation, then the pin rows set (a `_raw` case keeps them)
            rc, out = run_lint(d)
            ok = (rc != 0) if expect_nonzero else (rc == 0)
            if ok and expect_in is not None and expect_in not in out:
                ok = False
                out += f"\n(expected the failure to name: {expect_in!r})"
            verdict = "ok" if ok else "FAIL"
            print(f"  [{verdict}] {label}: exit={rc}")
            if not ok:
                failures.append(f"{label}: exit={rc}\n{out.rstrip()}")

    print("check_gate_wiring self-test")

    # Positive control. Without it, every mutation below could be passing
    # because the scratch tree is broken for an unrelated reason.
    case("unmutated scratch copy -> PASS", None, expect_nonzero=False)

    def lie_history(d: Path) -> None:
        p = d / "scripts/check_gate_wiring.py"
        text, n = re.subn(r"_selfhost_identity\.py=\d+", "_selfhost_identity.py=1", p.read_text(encoding="utf-8"), 1)
        assert n == 1, "the history row of _selfhost_identity.py is gone: the lie plants nothing"
        p.write_text(text, encoding="utf-8")

    case("history row that lies about a line count -> RED", lie_history, True, "history row says 1")

    def drop_history(d: Path) -> None:
        (d / "examples/mindc_mind/_selfhost_identity.py").unlink()

    case("absent harness history file -> RED", drop_history, True, "harness history: missing")
    case("history baseline commit absent -> RED", lambda d: (d / ".git/objects/info/alternates").unlink(), True, "not in this checkout")

    # Exercise the split keystone build/run control with bounded fakes.
    for mode in ("keystone_ok", "build_incomplete"):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            scratch(d)
            text = (d / "scripts/preflight.sh").read_text()
            start = text.index('  step "CI build-test cargo feature matrix parity')
            end = text.index('  step "cross-substrate determinism', start)
            segment = text[start:end]
            fake = d / "bin"
            fake.mkdir()
            cargo = fake / "cargo"
            cargo.write_text(f"#!{sys.executable}\nimport os, sys\nmode = os.environ['PREFLIGHT_TEST_MODE']\n"
                             "if '--no-run' in sys.argv[1:]:\n    sys.exit(130 if mode == 'build_incomplete' else 0)\n"
                             "print('test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')\n")
            cargo.chmod(0o755)
            (d / "scripts/workflow_scan.py").write_text(
                "print('cargo test matrix: rows=11 failed_rows=0')\n", encoding="utf-8"
            )
            env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"],
                       PREFLIGHT_TEST_MODE=mode)
            script = ('set -uo pipefail\nfailed=0\nstep() { :; }\n'
                      'bad() { printf "%s\\n" "$*"; failed=1; }\n'
                      + segment + '\nexit "$failed"\n')
            result = subprocess.run(["bash", "-c", script], cwd=d, env=env,
                                    capture_output=True, text=True, timeout=30)
            output = result.stdout + result.stderr
            if mode == "keystone_ok":
                ok = result.returncode == 0 and "7/7 byte-identical" in output
            else:
                ok = (result.returncode != 0 and "BUILD_INCOMPLETE" in output
                      and "cross-substrate byte-identity regression" not in output
                      and "keystone NOT 7/7" not in output)
            print(f"  [{'ok' if ok else 'FAIL'}] executed preflight {mode}: exit={result.returncode}")
            if not ok:
                failures.append(f"executed preflight {mode}: {output}")

    # Run the real scanner entry point against argv-recording fake cargo.  This
    # pins the CI_ROWS semantic CI rows, positive-count contract, dynamic lock option,
    # and the exact pre-`--` location of injected Cargo options.
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        scratch(d)
        scanner = d / "scripts/workflow_scan.py"
        fake = d / "bin"
        fake.mkdir()
        cargo = fake / "cargo"
        cargo.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys, time\n"
            "args = sys.argv[1:]\n"
            "with open(os.environ['PREFLIGHT_ARGV_LOG'], 'a') as f: f.write(json.dumps(args) + '\\n')\n"
            "with open(os.environ['PREFLIGHT_ARGV_LOG'] + '.env', 'a') as f:\n"
            "    f.write(os.environ.get('MIND_BENCH_REQUIRE', 'unset') + ' ' "
            "+ os.environ.get('MIND_INTDOT_VNNI_VERIFY', 'unset') + '\\n')\n"
            "if os.environ.get('PREFLIGHT_TIMEOUT_PROBE') == '1' and 'timeout-probe' in args: time.sleep(2)\n"
            "n = 0 if os.environ.get('PREFLIGHT_EMPTY') == '1' else 1\n"
            "print(f'test result: ok. {n} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')\n"
            "if n: print('test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out')\n",
            encoding="utf-8")
        cargo.chmod(0o755)
        log = d / "argv.log"
        # Both tier-owned variables are exported to the parent, as the launch
        # that measured the defect did. The control proves the fake sees them.
        env = dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"],
                   PREFLIGHT_ARGV_LOG=str(log),
                   MIND_BENCH_REQUIRE="1", MIND_INTDOT_VNNI_VERIFY="1")
        control_log = d / "control.log"
        subprocess.run([str(cargo)], cwd=d, env=dict(env, PREFLIGHT_ARGV_LOG=str(control_log)),
                       capture_output=True, text=True, timeout=15, check=True)
        exact = subprocess.run([sys.executable, str(scanner), "run_cargo_test_matrix"],
                               cwd=d, env=env, capture_output=True, text=True, timeout=15)
        recorded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        control_seen = (d / "control.log.env").read_text(encoding="utf-8").splitlines()
        rows_seen = (d / "argv.log.env").read_text(encoding="utf-8").splitlines()
        ok = control_seen == ["1 1"] and rows_seen == ["unset unset"] * CI_ROWS
        print(f"  [{'ok' if ok else 'FAIL'}] matrix rows do not inherit MIND_BENCH_REQUIRE/MIND_INTDOT_VNNI_VERIFY")
        if not ok:
            failures.append(f"matrix env probe: control={control_seen}, rows={sorted(set(rows_seen))}")
        bare = ["test", "--verbose", "--no-default-features", "--no-fail-fast"]
        ok = (exact.returncode == 0 and len(recorded) == CI_ROWS and bare in recorded
              and any("ffi::sys" in argv for argv in recorded) and any(argv[-2] == "autodiff_loop_refusal" for argv in recorded)
              and any("ffi_header" in argv for argv in recorded)
              and all("--locked" not in argv for argv in recorded))
        print(f"  [{'ok' if ok else 'FAIL'}] typed executor preserves {CI_ROWS} unlocked CI argv: exit={exact.returncode}")
        if not ok:
            failures.append(f"typed argv probe: exit={exact.returncode}, recorded={recorded}, output={exact.stdout + exact.stderr}")

        log.write_text("", encoding="utf-8")
        empty_env = dict(env, PREFLIGHT_EMPTY="1")
        empty = subprocess.run([sys.executable, str(scanner), "run_cargo_test_matrix"],
                               cwd=d, env=empty_env, capture_output=True, text=True, timeout=15)
        empty_argv = log.read_text(encoding="utf-8").splitlines()
        ok = empty.returncode != 0 and len(empty_argv) == CI_ROWS and "passed=0" in empty.stdout
        print(f"  [{'ok' if ok else 'FAIL'}] zero-test matrix rows fail closed: exit={empty.returncode}")
        if not ok:
            failures.append(f"zero-test probe: exit={empty.returncode}, rows={len(empty_argv)}, output={empty.stdout + empty.stderr}")

        (d / "Cargo.lock").touch()
        log.write_text("", encoding="utf-8")
        locked = subprocess.run([sys.executable, str(scanner), "run_cargo_test_matrix"],
                                cwd=d, env=env, capture_output=True, text=True, timeout=15)
        locked_argv = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        ok = (locked.returncode == 0 and len(locked_argv) == CI_ROWS
              and all("--locked" in argv[:argv.index("--") if "--" in argv else len(argv)]
                      for argv in locked_argv))
        print(f"  [{'ok' if ok else 'FAIL'}] typed executor preserves locked CI argv: exit={locked.returncode}")
        if not ok:
            failures.append(f"locked argv probe: exit={locked.returncode}, recorded={locked_argv}, output={locked.stdout + locked.stderr}")

        # A one-second workflow timeout must stop a sleeping row, report it,
        # continue through the remaining rows, and return non-zero.
        commands = ['timeout 1 cargo test --no-default-features timeout-probe -- "case  one"']
        commands.extend(f"cargo test --no-default-features case-{n}" for n in range(1, 10))
        body = "\n".join(f"          {command}" for command in commands)
        (d / ".github/workflows/ci.yml").write_text(
            "name: fixture\njobs:\n  build_test:\n    steps:\n      - name: test\n        run: |\n" + body + "\n",
            encoding="utf-8",
        )
        (d / "Cargo.lock").unlink()
        log.write_text("", encoding="utf-8")
        timeout_env = dict(env, PREFLIGHT_TIMEOUT_PROBE="1")
        timed = subprocess.run([sys.executable, str(scanner), "run_cargo_test_matrix"],
                               cwd=d, env=timeout_env, capture_output=True, text=True, timeout=15)
        timed_argv = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        first = timed_argv[0] if timed_argv else []
        separator = first.index("--") if "--" in first else -1
        ok = (timed.returncode != 0 and len(timed_argv) == 10
              and "timed out after 1s" in (timed.stdout + timed.stderr)
              and separator > 0 and "--no-fail-fast" in first[:separator]
              and first[separator + 1:] == ["case  one"])
        print(f"  [{'ok' if ok else 'FAIL'}] typed executor timeout fails closed: exit={timed.returncode}")
        if not ok:
            failures.append(f"timeout probe: exit={timed.returncode}, argv={timed_argv}, output={timed.stdout + timed.stderr}")

        # Parse errors fail before cargo can certify an empty or partial matrix.
        (d / ".github/workflows/ci.yml").write_text(
            "name: fixture\njobs:\n  build_test:\n    steps:\n      - run: |\n          cargo test 'unterminated\n",
            encoding="utf-8",
        )
        log.write_text("", encoding="utf-8")
        malformed = subprocess.run([sys.executable, str(scanner), "run_cargo_test_matrix"],
                                   cwd=d, env=env, capture_output=True, text=True, timeout=15)
        ok = malformed.returncode != 0 and not log.read_text(encoding="utf-8")
        print(f"  [{'ok' if ok else 'FAIL'}] malformed matrix fails before execution: exit={malformed.returncode}")
        if not ok:
            failures.append(f"malformed matrix probe: exit={malformed.returncode}, output={malformed.stdout + malformed.stderr}")

        (d / ".github/workflows/ci.yml").write_text(
            "name: fixture\njobs:\n  build_test:\n    steps:\n      - run: |\n"
            "          cargo test\n" +
            "\n".join(f"          cargo test --no-default-features case-{n}" for n in range(1, 10)) + "\n",
            encoding="utf-8",
        )
        log.write_text("", encoding="utf-8")
        empty_argv_row = subprocess.run(
            [sys.executable, str(scanner), "run_cargo_test_matrix"], cwd=d, env=env,
            capture_output=True, text=True, timeout=15,
        )
        ok = empty_argv_row.returncode != 0 and not log.read_text(encoding="utf-8")
        print(f"  [{'ok' if ok else 'FAIL'}] empty parsed argv fails before execution: exit={empty_argv_row.returncode}")
        if not ok:
            failures.append(f"empty argv probe: exit={empty_argv_row.returncode}, output={empty_argv_row.stdout + empty_argv_row.stderr}")

    # WSP-06(a): the local cargo-test leg must be mechanically derived from the
    # CI build_test rows. Removing the derivation must be diagnosed by name.
    def remove_matrix_derivation(d: Path) -> None:
        p = d / "scripts/preflight.sh"
        text = p.read_text(encoding="utf-8").replace(
            "scripts/workflow_scan.py run_cargo_test_matrix",
            "scripts/workflow_scan.py missing_matrix", 1)
        p.write_text(text, encoding="utf-8")
    case("preflight matrix derivation removed -> RED", remove_matrix_derivation,
         expect_nonzero=True, expect_in="cargo_test_matrix call")

    def add_unconditional_feature(d: Path) -> None:
        p = d / "scripts/workflow_scan.py"
        text = p.read_text(encoding="utf-8").replace(
            "inserted: list[str] = []",
            'inserted: list[str] = ["--features", "std-surface"]', 1)
        p.write_text(text, encoding="utf-8")
    case("bare matrix row forced to std-surface -> RED", add_unconditional_feature,
         expect_nonzero=True, expect_in="typed replay does not preserve")

    def mutate(p: Path, old: str, new: str, label: str) -> None:
        """Replace once, and FAIL LOUDLY when the anchor is gone.

        A mutation whose anchor no longer exists silently mutates nothing, the
        gate stays green, and the control reports itself as proving something.
        Two controls here were vacuous exactly that way after the keystone
        `BUILD_INCOMPLETE=1` assignment was removed.
        """
        text = p.read_text(encoding="utf-8")
        if old not in text:
            raise SystemExit(f"test_gate_wiring: mutation anchor absent for {label}: {old!r}")
        p.write_text(text.replace(old, new, 1), encoding="utf-8")

    def remove_keystone_bare_flag(d: Path) -> None:
        mutate(d / "scripts/preflight.sh",
               "MIND_BENCH_REQUIRE=1 cargo test --release --no-default-features \\",
               "MIND_BENCH_REQUIRE=1 cargo test --release \\",
               "keystone bare-feature parity")
    case("keystone bare-feature parity removed -> RED", remove_keystone_bare_flag,
         expect_nonzero=True, expect_in="keystone preflight invocation lacks --no-default-features")

    def remove_selector_replay(d: Path) -> None:
        mutate(d / "scripts/workflow_scan.py",
               "return argv[:separator] + inserted + argv[separator:]",
               "return argv[:1] + inserted",
               "typed selector replay")
    case("CI target selector replay removed -> RED", remove_selector_replay,
         expect_nonzero=True, expect_in="typed replay does not preserve")

    def replace_matrix_with_fake_success(d: Path) -> None:
        mutate(d / "scripts/workflow_scan.py",
               'command = ["cargo", "test", *argv]',
               'command = ["true"]',
               "matrix cargo execution")
    case("matrix cargo execution replaced by fake success -> RED",
         replace_matrix_with_fake_success, expect_nonzero=True,
         expect_in="does not execute cargo test")

    def remove_row_timeout(d: Path) -> None:
        mutate(d / "scripts/workflow_scan.py",
               "capture_output=True, text=True, timeout=timeout,",
               "capture_output=True, text=True, timeout=None,",
               "matrix row timeout")
    case("CI row timeout protection removed -> RED", remove_row_timeout,
         expect_nonzero=True, expect_in="timeout protection")

    def remove_keystone_build_split(d: Path) -> None:
        # Collapse the two-phase keystone into one command by deleting the
        # --no-run build leg's distinguishing flag.
        mutate(d / "scripts/preflight.sh",
               "--test phase_g_keystone_bootstrap --no-run 2>&1); ks_build_rc=$?",
               "--test phase_g_keystone_bootstrap 2>&1); ks_build_rc=$?",
               "keystone build split")
    case("keystone build split removed -> RED", remove_keystone_build_split,
         expect_nonzero=True, expect_in="split build phase")

    def drop_build_incomplete_label(d: Path) -> None:
        mutate(d / "scripts/preflight.sh",
               "BUILD_INCOMPLETE: keystone build exited",
               "keystone build exited",
               "BUILD_INCOMPLETE label")
    case("BUILD_INCOMPLETE label removed -> RED", drop_build_incomplete_label,
         expect_nonzero=True, expect_in="BUILD_INCOMPLETE")

    def reintroduce_byte_identity_claim(d: Path) -> None:
        # An interrupted build must never be reported as a determinism result.
        mutate(d / "scripts/preflight.sh",
               "BUILD_INCOMPLETE: keystone build exited $ks_build_rc; determinism was not evaluated",
               "a cross-substrate byte-identity regression; do NOT push",
               "byte-identity mislabel")
    case("build failure relabelled a byte-identity regression -> RED",
         reintroduce_byte_identity_claim, expect_nonzero=True,
         expect_in="byte-identity regression")

    def add_stale_exclusion(d: Path) -> None:
        # A name added to the shrink-only set with no matching CI target.
        mutate(d / "scripts/preflight.sh",
               "PREFLIGHT_TEST_EXCLUSIONS=()",
               'PREFLIGHT_TEST_EXCLUSIONS=("no_such_ci_target")',
               "stale exclusion")
    case("exclusion with no matching CI target -> RED", add_stale_exclusion,
         expect_nonzero=True, expect_in="stale exemption")

    def undeclared_exclusion_filter(d: Path) -> None:
        # An exemption applied outside the declared array is undeclared.
        mutate(d / "scripts/preflight.sh",
               'for excluded in "${PREFLIGHT_TEST_EXCLUSIONS[@]}"; do',
               "for excluded in mindfuzz_cross_substrate; do",
               "undeclared exclusion filter")
    case("exemption filtered outside the declared array -> RED",
         undeclared_exclusion_filter, expect_nonzero=True,
         expect_in="not in the declared array")

    def remove_ci_keystone_feature(d: Path) -> None:
        p = d / ".github/workflows/ci.yml"
        text = p.read_text(encoding="utf-8")
        phase = text.index("phase_g_keystone_bootstrap")
        pos = text.rfind('"mlir-build std-surface cross-module-imports"', 0, phase)
        if pos < 0:
            raise SystemExit("test_gate_wiring: keystone feature marker absent")
        marker = '"mlir-build std-surface cross-module-imports"'
        text = text[:pos] + '"std-surface cross-module-imports"' + text[pos + len(marker):]
        p.write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", ".github/workflows/ci.yml"], cwd=d, check=True,
                       capture_output=True)
    case("CI keystone feature set drifted -> RED", remove_ci_keystone_feature,
         expect_nonzero=True, expect_in="keystone CI feature set differs")

    # THE mutation named by the finding: remove a gate step. A commit message is the one artifact a
    # later commit cannot correct, and until this lint existed nothing noticed that step's absence.
    def edit_wiring(rel: str, change, needle: str):
        def mutate(d: Path) -> None:
            p = d / ".github" / rel
            p.write_text(change(p.read_text(encoding="utf-8"), needle), encoding="utf-8")
        return mutate
    for label, workflow, script in (
            ("commit-message", "docs-claims.yml", "scripts/check_commit_messages.sh"),
            ("file attribution", "docs-claims.yml", "scripts/check_no_ai_attribution.sh"),
            ("arch-mind", "ci.yml", "scripts/arch_gate.sh")):
        case(f"{label} gate step deleted -> RED", edit_wiring(f"workflows/{workflow}", drop_step, script), expect_nonzero=True)
    # Each line of the version check keeps its argument. The release line has none: --local exits 0 with every pin open.
    for name, old, new in (("docs-claims.yml", " --self-test", ""), ("docs-claims.yml", " --local", ""), ("release.yml", "", " --local")):
        def edit_version_line(d: Path, rel: str = f".github/workflows/{name}", old: str = old, new: str = new) -> None:
            text, line = (d / rel).read_text(encoding="utf-8"), "scripts/check_version_alignment.py"
            assert f"{line}{old}\n" in text, "the version check line is gone: the edit plants nothing"
            (d / rel).write_text(text.replace(f"{line}{old}\n", f"{line}{new}\n"), encoding="utf-8")
        case(f"{name}: version check line{old or new} {'deleted' if old else 'added'} -> RED", edit_version_line, True,
             "no longer runs scripts/check_version_alignment.py")

    # The finding itself: each workflow that carries a gate must be in the release-required
    # manifest and run on both events, or a release can be cut from a commit where it never ran.
    for wf in ("docs-claims", "map-sdk", "cargo-deny"):
        case(f"{wf} row removed from the manifest -> RED", edit_wiring("required-ci-jobs.tsv", drop_manifest_row, wf + ".yml:"),
             True, f"has no row for {wf}.yml")
    for wf, event in (*((w, e) for w in ("docs-claims", "map-sdk", "cargo-deny") for e in ("push", "pull_request", "workflow_dispatch")), ("release", "push")):
        case(f"{wf} {event} trigger removed -> RED", edit_wiring(f"workflows/{wf}.yml", drop_manifest_row, f"  {event}:"),
             True, f"{wf}.yml: `on.{event}` is absent")

    # A row whose job does not exist is a gate the release verifier looks for and never finds.
    def rename_job(d: Path) -> None:
        p = d / ".github/workflows/docs-claims.yml"
        p.write_text(p.read_text(encoding="utf-8").replace("\n  docs-claims:\n",
                                                           "\n  docs-claims-renamed:\n"),
                     encoding="utf-8")
    case("manifest job id absent from its workflow -> RED", rename_job, expect_nonzero=True)
    case("a job of the called build with no steps -> RED", edit_wiring("workflows/release-build.yml", lambda t, n: t.replace(n, n + "  empty:\n    runs-on: x\n"), "jobs:\n"), True, "declares no steps")

    # Prose is not a gate: mentioning the script in a comment must not satisfy
    # the step requirement.
    def comment_out_step(d: Path) -> None:
        p = d / ".github/workflows/docs-claims.yml"
        txt = drop_step(p.read_text(encoding="utf-8"), "scripts/check_json_not_evidence.sh")
        txt = txt.replace("jobs:\n", "jobs:\n  # runs scripts/check_json_not_evidence.sh\n", 1)
        p.write_text(txt, encoding="utf-8")
    case("gate named only in a comment -> RED", comment_out_step, expect_nonzero=True)

    # Local defence-in-depth: the reconciled hooks directory must carry the
    # commit-msg hook, or the documented install silently drops it.
    def del_commit_msg_hook(d: Path) -> None:
        (d / ".githooks/commit-msg").unlink()
        subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
    case(".githooks/commit-msg removed -> RED", del_commit_msg_hook, expect_nonzero=True)

    # git execs a hook; without the executable bit it is skipped in silence.
    # `core.fileMode=false` hides a local chmod from git entirely, so the bit is
    # asserted against the INDEX.
    def unset_exec_bit(d: Path) -> None:
        subprocess.run(["git", "update-index", "--chmod=-x", ".githooks/commit-msg"],
                       cwd=d, check=True, capture_output=True)
    case("hook not executable in the index -> RED", unset_exec_bit, expect_nonzero=True)

    # An older clone symlinks the PAYLOAD script into the hooks directory; git skips a
    # target that is not executable, so its index mode is as load-bearing as the wrapper's.
    def unset_payload_exec_bit(d: Path) -> None:
        subprocess.run(["git", "update-index", "--chmod=-x", "scripts/commit-msg-hook.sh"],
                       cwd=d, check=True, capture_output=True)
    case("hook payload script not executable in the index -> RED",
         unset_payload_exec_bit, expect_nonzero=True)
    case("source-only gate out of pre-commit -> RED", lambda d: mutate(d / ".githooks/pre-commit", " -B scripts/check_no_binaries.py", "", "source-only gate"), expect_nonzero=True, expect_in=".githooks/pre-commit does not reach -B scripts/check_no_binaries.py")
    def del_posthooks(d: Path) -> None:
        (d / ".githooks/post-commit").unlink()
        subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
    case(".githooks/post-commit removed -> RED", del_posthooks, expect_nonzero=True)

    # The harness ratchet: every tracked .py/.sh is harness, the file class that grows
    # unnoticed. It is a ratchet only if going over is RED and an empty scan is RED too.
    def overflow_harness(d: Path) -> None:
        room = d / "scratch_overflow"
        room.mkdir()
        for i in range(HARNESS_CEILING + 1):
            (room / f"h{i:04d}.py").write_text("# harness\n", encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
    case(f"tracked .py/.sh over the ceiling ({HARNESS_CEILING}) -> RED", overflow_harness, True, "exceeds the recorded ceiling")

    # `0 <= ceiling` is the shape of a vacuous pass (a broken pathspec reports a clean tree
    # forever); the scratch fails for OTHER missing inputs here, so this case pins the REASON.
    def erase_harness(d: Path) -> None:
        for f in list(d.rglob("*.py")) + list(d.rglob("*.sh")):
            f.unlink()
        subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
    case("no tracked .py/.sh at all -> RED (not a vacuous pass)", erase_harness, True, "matched no .py/.sh at all")

    release_cases(case)  # the release limits of the close-out: scripts/test_release_limits.py
    script_cases(failures)

    # preflight stops at the start, with ONE named failure, on a python3 older
    # than 3.12. The fake python3 reports a chosen version through the real
    # interpreter, so the comparison itself is exercised, not a canned verdict.
    def fake_python3(d: Path, version: tuple[int, int, int]) -> dict[str, str]:
        fake = d / "pybin"
        fake.mkdir()
        (fake / "python3").write_text(
            f"#!{sys.executable}\n"
            "import sys\n"
            f"V = {version!r}\n"
            "if sys.argv[1:2] == ['--version']:\n"
            "    print('Python %d.%d.%d' % V)\n"
            "    sys.exit(0)\n"
            "if sys.argv[1:2] == ['-c']:\n"
            "    sys.version_info = V\n"
            "    exec(sys.argv[2])\n"
            "sys.exit(1)\n", encoding="utf-8")
        (fake / "python3").chmod(0o755)
        (fake / "cargo").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        (fake / "cargo").chmod(0o755)
        return dict(os.environ, PATH=str(fake) + os.pathsep + os.environ["PATH"])

    for version, stops in (((3, 9, 6), True), ((3, 11, 99), True), ((3, 12, 0), False)):
        label = ".".join(map(str, version))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            scratch(d)
            env = fake_python3(d, version)
            text = (d / "scripts/preflight.sh").read_text(encoding="utf-8")
            marker = "require_python_312() {"
            if text.count(marker) != 1:
                failures.append(f"preflight python guard: {marker!r} not found exactly once")
                continue
            if stops:
                try:
                    run = subprocess.run(["bash", "scripts/preflight.sh"], cwd=d, env=env,
                                         capture_output=True, text=True, timeout=60)
                    rc, out = run.returncode, run.stdout + run.stderr
                except subprocess.TimeoutExpired:
                    rc, out = -1, "timed out: preflight kept running past the python guard"
                ok = (rc == 1 and out.count("FAIL:") == 1 and "older than 3.12" in out
                      and f"Python {label}" in out and "==" not in out)
            else:
                body = text[text.index(marker):]
                body = body[:body.index("\n}\n") + 3]
                script = ('set -uo pipefail\nbad() { printf "FAIL: %s\\n" "$*"; }\n'
                          + body + "\nrequire_python_312\n")
                run = subprocess.run(["bash", "-c", script], cwd=d, env=env,
                                     capture_output=True, text=True, timeout=30)
                rc, out = run.returncode, run.stdout + run.stderr
                ok = rc == 0 and not out
            print(f"  [{'ok' if ok else 'FAIL'}] preflight python {label} "
                  f"{'stops with one named failure' if stops else 'passes the guard'}: exit={rc}")
            if not ok:
                failures.append(f"preflight python guard {label}: exit={rc}\n{out.rstrip()[-1500:]}")

    # The commit-message range base. Every case runs the real resolver and the
    # real step in its own repository. A mutant of the resolver must turn the
    # cases it names red, or the cases do not pin that line.
    pf_text = (ROOT / "scripts/preflight.sh").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        repos: dict[str, tuple[Path, dict[str, str]]] = {}
        for key, _, main_at, origin_at, _, credit, _ in HYGIENE_CASES:
            repo = Path(td) / key
            repo.mkdir()
            repos[key] = (repo, build_hygiene_repo(repo, main_at, origin_at, credit))

        def verdicts(script: str) -> dict[str, str]:
            return {key: hygiene_problem(script, *repos[key], env_base, want)
                    for key, _, _, _, env_base, _, want in HYGIENE_CASES}
        real = verdicts(hygiene_script(pf_text))
        for key, verdict, *_ in HYGIENE_CASES:
            # Only a passing case prints its verdict line; a failing one prints the reason.
            print(f"  [{'FAIL' if real[key] else 'ok'}] "
                  + (f"hygiene case {key}: {real[key]}" if real[key] else f"hygiene base: {verdict}"))
            if real[key]:
                failures.append(f"hygiene case {key}: {real[key]}")
        for name, old, new, red in HYGIENE_MUTANTS:
            if pf_text.count(old) != 1:
                failures.append(f"hygiene mutant {name!r}: anchor {old!r} is not in preflight.sh exactly once")
                print(f"  [FAIL] hygiene mutant {name}: anchor not found exactly once")
                continue
            script = hygiene_script(pf_text.replace(old, new, 1))
            syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
            if syntax.returncode:  # a script that does not parse is red for the wrong reason
                failures.append(f"hygiene mutant {name!r} does not parse: {syntax.stderr.strip()}")
                print(f"  [FAIL] hygiene mutant {name}: the mutated script does not parse")
                continue
            got = verdicts(script)
            alive = [k for k in red if not got[k]]
            print(f"  [{'FAIL' if alive else 'ok'}] hygiene mutant {name} -> RED in {', '.join(red)}")
            if alive:
                failures.append(f"hygiene mutant {name!r} stays green in: {alive}")

    # And the real tree must pass, from the real repo root.
    rc, out = run_lint(ROOT)
    print(f"  [{'ok' if rc == 0 else 'FAIL'}] real tree -> PASS: exit={rc}")
    if rc != 0:
        failures.append(f"real tree: exit={rc}\n{out.rstrip()}")

    if failures:
        print("\ncheck_gate_wiring self-test: FAIL")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\ncheck_gate_wiring self-test: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
