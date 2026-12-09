#!/usr/bin/env python3
"""Self-test for the exact-SHA identity row of scripts/check_commit_messages.sh.

The gate lists ONE public squash-merge commit (a personal author, a house
co-author trailer written by the merge itself) in IDENTITY_EXACT. This file
pins the scope of that row: the commit is excused by its full sha only, for its
author check and for exactly one message line, and nothing else; a row whose
commit is not in an --identity range fails the gate, so the list cannot go
stale. A pass on today's history proves nothing about the guards, so every
guard has a case that goes RED when the guard is cut (the scratch cases build a
tiny repo and aim the row at one of its commits; the gate bytes are the same).

Run: ``python3 scripts/test_identity_exact.py`` (no third-party deps).
Companion of scripts/test_no_ai_attribution.py (the older identity cases).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CCM = ROOT / "scripts" / "check_commit_messages.sh"
PATTERNS = ROOT / "scripts" / "ai_attribution_patterns.sh"

HOUSE = ("STARGA Inc", "noreply@star.ga")
PLATFORM = ("GitHub", "noreply@github.com")
OTHER = ("Some Person", "person@example.com")
HOUSE_TRAILER = "Co-authored-by: STARGA Inc <noreply@star.ga>"
ROW = ("6192fa31edf478d0b14f6135db9df00f1a4ada25", "squash merge of 2026-11-23, public")
LOG_FORM = "identity exemption (exact sha; author check and the one house co-author line): "

failures: list[str] = []
checked = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global checked
    checked += 1
    if cond:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}{': ' + detail if detail else ''}")
        failures.append(name)


def git(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          capture_output=True, text=True)


def rulebook(var: str) -> str:
    # Sourced from the gate's own rulebook, never hand-copied: this file is
    # inside the attribution scan, so no vendor token may be written here.
    r = subprocess.run(["bash", "-c", f'. "{PATTERNS}"; printf "%s" "${var}"'],
                       capture_output=True, text=True, check=True)
    if not r.stdout.strip():
        raise SystemExit(f"test_identity_exact: {PATTERNS.name} defined no {var}")
    return r.stdout.strip()


CREDIT = (f"- notes.md - {rulebook('AI_NAMES').split('|')[0]} "
          f"{rulebook('CREDIT_WORDS').split('|')[0]} of the lowering pass")


def commit_as(repo: Path, msg: str, author, committer) -> str:
    env = os.environ.copy()
    env["GIT_AUTHOR_NAME"], env["GIT_AUTHOR_EMAIL"] = author
    env["GIT_COMMITTER_NAME"], env["GIT_COMMITTER_EMAIL"] = committer
    subprocess.run(["git", "commit", "-q", "--allow-empty", "-m", msg],
                   cwd=repo, env=env, check=True, capture_output=True, text=True)
    return git("rev-parse", "HEAD", cwd=repo).stdout.strip()


def scratch_run(commits, listed: int, *args: str, rng: str = "BASE", row=None, env=None):
    """Scratch repo: a house base commit, then `commits` (msg, author,
    committer). The gate copy has its one row re-aimed at commit `listed`
    (`row` maps that sha to the sha written in the row; `env` replaces the child
    environment). Returns (result, shas)."""
    with tempfile.TemporaryDirectory() as td:
        repo = Path(td)
        git("init", "-q", cwd=repo)
        base = commit_as(repo, "chore: base", HOUSE, HOUSE)
        shas = [commit_as(repo, m, a, c) for m, a, c in commits]
        want = (row or (lambda s: s))(shas[listed])
        text, n = re.subn(r'"[0-9a-f]{40}\|', f'"{want}|',
                          CCM.read_text(), count=1)
        check("scratch gate copy re-aims exactly one exact-SHA row", n == 1, f"n={n}")
        (repo / "scripts").mkdir()
        shutil.copy2(PATTERNS, repo / "scripts" / PATTERNS.name)
        (repo / "scripts" / CCM.name).write_text(text)
        span = f"{base}..HEAD" if rng == "BASE" else "HEAD~1..HEAD"
        r = subprocess.run(["bash", "scripts/check_commit_messages.sh", *args, span],
                           cwd=repo, capture_output=True, text=True, env=env)
        return r, shas


def case_row_is_the_one_public_commit() -> None:
    rows = re.findall(r'^\s*"([0-9a-f]{40})\|([^"]+)"', CCM.read_text(), re.M)
    check("exact-SHA identity list holds the one public squash-merge commit",
          rows == [ROW], f"rows={rows}")


def case_real_history() -> None:
    has_tag = subprocess.run(["git", "cat-file", "-e", "v0.10.4^{commit}"], cwd=ROOT,
                             capture_output=True).returncode == 0
    check("tag v0.10.4 is in this checkout (fetch tags: fetch-depth 0)", has_tag)
    if not has_tag:
        return
    r = subprocess.run(["bash", str(CCM), "--identity", "v0.10.4..HEAD"], cwd=ROOT,
                       capture_output=True, text=True)
    check("--identity v0.10.4..HEAD gives status 0",
          r.returncode == 0, f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")
    with tempfile.TemporaryDirectory() as td:
        clone = Path(td) / "c"
        git("clone", "-q", "--shared", str(ROOT), str(clone), cwd=Path(td))
        commit_as(clone, "chore: planted", OTHER, HOUSE)
        rp = subprocess.run(["bash", str(CCM), "--identity", "v0.10.4..HEAD"],
                            cwd=clone, capture_output=True, text=True)
        check("a planted commit with a personal author gives status 1",
              rp.returncode == 1 and "identity:" in rp.stdout,
              f"rc={rp.returncode} out={rp.stdout.strip()[-300:]!r}")


def case_listed_commit_scope() -> None:
    ok = (f"docs: listed\n\n{HOUSE_TRAILER}", OTHER, PLATFORM)
    tip = ("chore: tip", HOUSE, HOUSE)
    r, s = scratch_run([ok, tip], 0, "--identity")
    check("a listed commit with a personal author and the house trailer -> PASS",
          r.returncode == 0, f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")
    line = f"{LOG_FORM}{s[0]} - {ROW[1]}"
    check("the exemption log line names both lifted checks, the sha and the reason",
          line in r.stdout.splitlines(), f"out={r.stdout.strip()[:300]!r}")
    cases = [  # (name, listed commit, want text)
        ("a listed commit keeps the message rules (a credit line) -> RED",
         (f"docs: listed\n\n{CREDIT}", OTHER, PLATFORM), "msg:"),
        ("a listed commit keeps the co-author rule for any other name -> RED",
         ("docs: listed\n\nCo-authored-by: Some Person <person@example.com>",
          OTHER, PLATFORM), "msg:"),
        ("a listed commit loses only ONE house trailer line: a second one -> RED",
         (f"docs: listed\n\n{HOUSE_TRAILER}\n{HOUSE_TRAILER}", OTHER, PLATFORM), "msg:"),
        ("a listed commit keeps the committer rule -> RED",
         ok[:2] + (OTHER,), "committer"),
    ]
    for name, listed, want in cases:
        r, _ = scratch_run([listed, tip], 0, "--identity")
        check(name, r.returncode == 1 and want in r.stdout,
              f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")


def case_filter_failure_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as td:  # an awk that dies must not read as a pass
        fake = Path(td) / "awk"
        fake.write_text("#!/bin/sh\nexit 3\n")
        fake.chmod(0o755)
        env = {**os.environ, "PATH": f"{td}:{os.environ['PATH']}"}
        ok = (f"docs: listed\n\n{HOUSE_TRAILER}", OTHER, PLATFORM)
        r, _ = scratch_run([ok, ("chore: tip", HOUSE, HOUSE)], 0, "--identity", env=env)
        check("a message filter that fails makes the gate fail closed",
              r.returncode == 1 and "failing closed" in r.stdout,
              f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")


def case_scope_stays_one_sha() -> None:
    ok = (f"docs: listed\n\n{HOUSE_TRAILER}", OTHER, PLATFORM)
    for mode, args in (("default mode", ()), ("--identity", ("--identity",))):
        r, s = scratch_run([ok, ("docs: unlisted\n\n" + HOUSE_TRAILER, HOUSE, HOUSE)],
                           0, *args)
        check(f"an unlisted house commit with the house trailer is RED ({mode})",
              r.returncode == 1 and f"::error::{s[1]} " in r.stdout
              and f"::error::{s[0]} " not in r.stdout,
              f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")
    r, s = scratch_run([ok, ("chore: second personal commit", OTHER, HOUSE)],
                       0, "--identity")
    check("an unlisted commit with the same personal author is still RED",
          r.returncode == 1 and "identity:" in r.stdout and f"::error::{s[1]} " in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")
    r, s = scratch_run([ok, ("chore: tip", HOUSE, HOUSE)], 0, "--identity",
                       row=lambda sha: sha[:7] + "0" * 33)
    check("a row that shares only the first 7 hex digits with a commit does not match it",
          r.returncode == 1 and "identity:" in r.stdout and "stale" in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")


def case_no_stale_row() -> None:
    ok = (f"docs: listed\n\n{HOUSE_TRAILER}", OTHER, PLATFORM)
    tip = ("chore: tip", HOUSE, HOUSE)
    r, _ = scratch_run([ok, tip], 0, "--identity", rng="TIP")
    check("a listed sha that is not in the --identity range gives status 1",
          r.returncode == 1 and "stale identity row" in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")
    r, _ = scratch_run([ok, tip], 0, rng="TIP")
    check("a pull-request range without the listed sha is not stale -> PASS",
          r.returncode == 0 and "0 offending" in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()[-300:]!r}")


def main() -> int:
    for case in (case_row_is_the_one_public_commit, case_real_history,
                 case_listed_commit_scope, case_filter_failure_fails_closed,
                 case_scope_stays_one_sha,
                 case_no_stale_row):
        case()
    # No `asserted=` line on purpose: scripts/run_gate.py counts the verdict
    # lines that check() prints and refuses a gate that publishes its own.
    if failures:
        print(f"::error::identity-exact self-test: {len(failures)} FAILED: {failures}")
        return 1
    print(f"identity-exact self-test: PASS ({checked} properties)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
