#!/usr/bin/env python3
"""The two rules that a landing on main meets before the push.

  rust-lines  The Rust lines of src and of tests are at most those of the parent, the main tip that the landing goes on.
              src is src/, build.rs and build_support/. A number of .github/rust-line-limit.tsv goes up only in a commit
              that changes that file alone, never above the count of the tag v0.10.8; the landing that holds that commit
              may grow up to it. Job docs-claims runs this (docs-claims.yml).
  ready       The one required check of main (job `ready` of ci.yml; only its run on land/next has the name `Ready`):
              each job of the run passed, a skipped one is not a pass, each required workflow of the commit ran and passed,
              and each workflow whose push filter matches a file of the whole landing did too (landing_ready.py).

`rust-lines [--base REV]`, `ready`, `self-test` (each rule is red on a planted change). A thing that can not be read is red.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import verify_ci_green as green
from landing_ready import LAND, _fake_api, _run, filter_cases, needs_faults, ready_cases, sibling_faults, started_by
from release_rules import ready_wiring_faults
from workflow_scan import workflow_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "mindc_mind"))
from _selfhost_sources import start_child  # noqa: E402  the one process start of the harness

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
LIMIT = ".github/rust-line-limit.tsv"
CEILING_TAG = "v0.10.8"
# Allowed for the landing of 0.10.9 alone, to the exact count. The release behind it takes the row out and names its own tag.
ONE_LANDING = {"src": 320340, "tests": 281163}
TREES = {"src": (":(glob)src/**/*.rs", "build.rs", ":(glob)build_support/**/*.rs"), "tests": (":(glob)tests/**/*.rs",)}
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
WAIT_S = 600  # for a sibling run that has not finished; under the 900 s of the gate runner


class Refused(Exception):
    """What the rule needs can not be read, so it is not measured: red."""


def clean_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_"))}


def git(root: Path, *args: str) -> str:
    done = start_child(["git", *args], cwd=root, capture_output=True, text=True, env=clean_env())
    if done.returncode:
        raise Refused(f"git {' '.join(args)}: {done.stderr.strip() or f'exit {done.returncode}'}")
    return done.stdout.strip()


def commit_of(root: Path, rev: str) -> str:
    return git(root, "rev-parse", "--verify", "--end-of-options", f"{rev}^{{commit}}")


def lines_added(root: Path, a: str, b: str, tree: str) -> int:
    """Rust lines of one tree at b minus those at a. A file that git will not count, by content or by attribute, is red."""
    out = git(root, "diff", "--numstat", "--no-renames", "--text", "--no-ext-diff", "--no-textconv", a, b, "--", *TREES[tree])
    rows = [ln.split("\t", 2) for ln in out.splitlines()]
    if hidden := [path for add, cut, path in rows if not (add.isdigit() and cut.isdigit())]:
        raise Refused(f"the lines of {hidden[0]} can not be counted: a Rust file is not binary (see .gitattributes)")
    return sum(int(add) - int(cut) for add, cut, _ in rows)


def limits(root: Path, rev: str) -> dict[str, int]:
    """The rows of the limit file at one commit; a commit without the file has no limit above its parent."""
    if not git(root, "ls-tree", "--name-only", rev, "--", LIMIT):
        return dict.fromkeys(TREES, 0)
    rows = [ln.split("\t") for ln in git(root, "show", f"{rev}:{LIMIT}").splitlines() if ln.strip() and not ln.startswith("#")]
    if sorted(r[0] for r in rows) != sorted(TREES) or any(len(r) != 2 or not r[1].isdigit() for r in rows):
        raise Refused(f"{LIMIT} at {rev[:9]}: want one row `<tree>\\t<lines>` for each of {sorted(TREES)}")
    return {name: int(n) for name, n in rows}


def base_of(root: Path, env: dict[str, str], explicit: str = "") -> str:
    """The parent that the landing is judged against, by event."""
    if explicit:
        return commit_of(root, explicit)
    event, ref = env.get("GITHUB_EVENT_NAME", ""), env.get("GITHUB_REF", "")
    if event == "pull_request":
        commit_of(root, "HEAD^2")  # the checkout is the merge into the base branch, which need not be main: rule R15
        return commit_of(root, "HEAD^1")
    if (event, ref) == ("push", "refs/heads/main"):
        return commit_of(root, env.get("BEFORE") or "no-before-of-this-push")
    main, head = commit_of(root, "refs/remotes/origin/main"), commit_of(root, "HEAD")
    if git(root, "merge-base", main, head) != main:
        raise Refused(f"HEAD {head[:9]} is not on top of origin/main {main[:9]}: main can not be fast-forwarded to it")
    return commit_of(root, "HEAD^1") if main == head and event != "push" else main


def line_faults(root: Path, base: str, head: str = "HEAD", allowed: dict[str, int] = ONE_LANDING) -> tuple[list[str], list[str]]:
    """(faults, one line for each tree) of the landing base..head."""
    faults, report = [], []
    old, new = limits(root, base), limits(root, head)
    for row in git(root, "rev-list", "--parents", f"{base}..{head}").splitlines():
        commit, *parents = row.split()
        above = [limits(root, p) for p in parents]
        if any(n > max((a[t] for a in above), default=0) for t, n in limits(root, commit).items()):
            changed = git(root, "diff-tree", "--no-commit-id", "--name-only", "-r", "--root", "--no-renames", commit).splitlines()
            if len(parents) > 1 or changed != [LIMIT]:
                faults.append(f"commit {commit[:9]} raises {LIMIT} and changes other files: a raise is a commit of its own")
    if any(new.values()):
        tagged = commit_of(root, f"refs/tags/{CEILING_TAG}")
        for tree, n in new.items():
            if n > (most := max(lines_added(root, EMPTY_TREE, tagged, tree), allowed.get(tree, 0))):
                faults.append(f"{LIMIT}: {tree} {n} is above {most}, the count of the tag {CEILING_TAG}")
    for tree in TREES:
        delta = lines_added(root, base, head, tree)
        report.append(f"Rust lines of {tree}: {delta:+d} against the parent {base[:9]}")
        if delta > 0 and not (new[tree] > old[tree] and lines_added(root, EMPTY_TREE, head, tree) <= new[tree]):
            faults.append(f"{tree} has {delta} more Rust lines than its parent {base[:9]}: take out as many, or a commit "
                          f"that changes {LIMIT} alone raises the number (at most the count of {CEILING_TAG})")
    return faults, report


def ready_faults(root: Path, env: dict[str, str], api, wait_s: float, sleep=time.sleep) -> tuple[list[str], list[str]]:
    """(faults, what passed) of the commit that `ready` judges; a landing is all that HEAD adds to main, not its last push."""
    event = env["GITHUB_EVENT_NAME"]
    files = git(root, "diff", "--name-only", "--no-renames", "-z", base_of(root, env), "HEAD").split("\0") if event == "push" else []
    started = started_by(CI.parent, [f for f in files if f]) if event == "push" else []
    rows = green.required_jobs(green.MANIFEST, "ci.yml")
    return sibling_faults(api, env["GITHUB_REPOSITORY"], env["HEAD_SHA"], event, rows, started, wait_s, sleep)


def run_ready() -> int:
    env = os.environ
    jobs = [j for j in workflow_jobs(CI) if j != "ready"]
    needs = json.loads(env["NEEDS"])
    faults = needs_faults(needs, jobs) + ready_wiring_faults(CI)
    for job in jobs:
        if needs.get(job, {}).get("result") == "success":
            print(f"[PASS] job {job}")
    more, passed = ready_faults(ROOT, dict(env), green.gh_api, WAIT_S)
    for line in passed:
        print(f"[PASS] {line}")
    for fault in faults + more:
        print(f"[FAIL] {fault}")
    return 1 if faults + more else 0


def run_rust_lines(argv: list[str]) -> int:
    explicit = argv[1] if argv[:1] == ["--base"] and len(argv) == 2 else ""
    faults, report = line_faults(ROOT, base_of(ROOT, dict(os.environ), explicit))
    for fault in faults:
        print(f"[FAIL] {fault}")
    for line in report:
        print(f"[{'FAIL' if faults else 'PASS'}] {line}")
    return 1 if faults else 0


# --- self-test: each rule green on a control and red on a planted change ---

IDENT = ("-c", "user.name=t", "-c", "user.email=t@t.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null")


def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, *IDENT, "commit", "-q", "--allow-empty", "-m", message)
    return commit_of(repo, "HEAD")


def _rows(src: int, tests: int) -> str:
    return f"src\t{src}\ntests\t{tests}\n"


def _refused(call) -> str:
    try:
        call()
    except Refused as exc:
        return str(exc)
    return ""


def line_cases(check) -> None:
    with tempfile.TemporaryDirectory(prefix="landing-") as tmp:
        repo = Path(tmp)
        git(repo, "init", "-q", "-b", "main")
        tagged = _commit(repo, {"src/a.rs": "a\nb\nc\n", "tests/t.rs": "t\nu\n", "build.rs": "x\n"}, "tagged")
        git(repo, "tag", CEILING_TAG)
        small = _commit(repo, {"src/a.rs": "a\nb\n"}, "one line less than the tag")

        def judge(*commits: dict[str, str], base: str = small, allowed: dict[str, int] | None = None) -> str:
            git(repo, "checkout", "-q", "--detach", base)
            for n, files in enumerate(commits):
                _commit(repo, files, f"c{n}")
            return "; ".join(line_faults(repo, base, allowed=allowed or {})[0])

        grow, limit = {"src/a.rs": "a\nb\nd\n"}, LIMIT
        check("the same lines are green", judge({"README": "x\n"}), "")
        check("fewer lines are green", judge({"src/a.rs": "a\n"}), "")
        check("one more line of src is red", judge(grow), "src has 1 more")
        check("one more line of tests is red", judge({"tests/t.rs": "t\nu\nv\n"}), "tests has 1 more")
        check("one more line of build.rs is red", judge({"build.rs": "x\ny\n"}), "src has 1 more")
        check("a line moved from src to tests is red", judge({"src/a.rs": "a\n", "tests/t.rs": "t\nu\nb\n"}), "tests has 1 more")
        check("a Rust file marked binary is red, not uncounted",
              _refused(lambda: judge({".gitattributes": "*.rs -diff\n", **grow})), "can not be counted")
        check("a new limit file with zeros is green", judge({limit: _rows(0, 0)}), "")
        check("a raise in a commit of its own lets the landing grow", judge({limit: _rows(4, 0)}, grow), "")
        check("a raise in the commit that grows is red", judge({limit: _rows(4, 0), **grow}), "a raise is a commit of its own")
        check("growth above the raised number is red", judge({limit: _rows(4, 0)}, {"src/a.rs": "a\nb\nd\ne\n"}), "src has 2 more")
        check("a raise above the count of the tag is red", judge({limit: _rows(5, 0)}, grow), "above 4, the count of the tag")
        check("the allowance of one landing lets the number go to it", judge({limit: _rows(5, 0)}, grow, allowed={"src": 5}), "")
        check("a raise above the allowance is red", judge({limit: _rows(6, 0)}, grow, allowed={"src": 5}), "above 5")
        git(repo, "checkout", "-q", "--detach", small)
        raised = _commit(repo, {limit: _rows(4, 0)}, "the raise, landed alone")
        check("an earlier raise gives no room to a later landing", judge(grow, base=raised), "src has 1 more")
        check("a limit file of another form is red", _refused(lambda: judge({limit: "src\t4\n"})), "want one row")
        git(repo, "checkout", "-q", "--detach", small)
        git(repo, "update-ref", "refs/remotes/origin/main", small)
        head = _commit(repo, {"README": "y\n"}, "on top of main")
        push = {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": "refs/heads/land/next"}
        check("land/next is judged against origin/main", base_of(repo, push) == small, True)
        check("a push to main is judged against its `before`",
              base_of(repo, {**push, "GITHUB_REF": "refs/heads/main", "BEFORE": tagged}) == tagged, True)
        check("a push to main with no `before` is red",
              _refused(lambda: base_of(repo, {**push, "GITHUB_REF": "refs/heads/main", "BEFORE": "0" * 40})), "git rev-parse")
        check("a pull request run without the merge commit is red",
              _refused(lambda: base_of(repo, {"GITHUB_EVENT_NAME": "pull_request"})), "HEAD^2")

        def pull(base: str, tip: str) -> str:
            """The faults of the checkout of a pull request: a merge commit of the tip into the base branch."""
            git(repo, "checkout", "-q", "--detach", base)
            git(repo, *IDENT, "merge", "-q", "--no-ff", "-m", "merge", tip)
            return "; ".join(line_faults(repo, base_of(repo, {"GITHUB_EVENT_NAME": "pull_request"}))[0])

        def fork(start: str, files: dict[str, str]) -> str:
            git(repo, "checkout", "-q", "--detach", start)
            return _commit(repo, files, "of a branch")

        # Both branches start at the tag; main has one line of src less since then.
        check("a pull request into main that grows by a line is red", pull(small, fork(tagged, {"src/n.rs": "n\n"})), "src has 1 more")
        check("a pull request into main with equal lines is green", pull(small, fork(tagged, {"src/n.rs": "n\n", "build.rs": ""})), "")
        first = fork(small, grow)
        second = fork(first, {"README": "s\n"})
        check("control: a pull request into another branch is judged against that branch", pull(first, second), "")
        git(repo, "checkout", "-q", "--detach", second)
        check("the head of that pull request is red as a landing", "; ".join(line_faults(repo, base_of(repo, push))[0]), "src has 1 more")
        git(repo, "checkout", "-q", "--detach", head)
        git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, {"README": "z\n"}, "main moved"))
        git(repo, "checkout", "-q", "--detach", head)
        check("a commit that is not on top of main is red", _refused(lambda: base_of(repo, push)), "not on top of")


def two_push_cases(check) -> None:
    """The real workflow files and real diffs: which workflows each push starts, and what `ready` says of the last commit."""
    rows = green.required_jobs(green.MANIFEST, "ci.yml")
    jobs = {n: [{"name": prefix, "conclusion": "success"} for _, _, prefix in rows] for n in range(200)}
    with tempfile.TemporaryDirectory(prefix="landing-") as tmp:
        repo = Path(tmp)
        git(repo, "init", "-q", "-b", "main")
        main = _commit(repo, {"src/parser/p.rs": "a\n", "README.md": "r\n"}, "the main tip")
        git(repo, "update-ref", "refs/remotes/origin/main", main)

        def pushed(before: str) -> list[dict]:
            files = git(repo, "diff", "--name-only", before, "HEAD").splitlines()
            return [_run(n, name) for n, name in enumerate(started_by(CI.parent, files), 1)]

        def judge(runs: list[dict]) -> str:
            env = {"GITHUB_EVENT_NAME": "push", "GITHUB_REF": f"refs/heads/{LAND}", "GITHUB_REPOSITORY": "o/r", "HEAD_SHA": "a" * 40}
            return "; ".join(ready_faults(repo, env, _fake_api(runs, jobs), 0, lambda s: None)[0])

        def by_hand(conclusion: str = "success", branch: str = LAND) -> list[dict]:
            return [_run(n, name, conclusion, event="workflow_dispatch", branch=branch)
                    for n, name in ((101, "bench-gate.yml"), (102, "crypto-vectors.yml"))]

        _commit(repo, {"README.md": "r2\n"}, "a text")
        check("a landing of a text alone needs no bench run", judge(pushed(main)), "")
        git(repo, "checkout", "-q", "--detach", main)
        source = _commit(repo, {"src/parser/p.rs": "slow\n"}, "a source change")
        check("a source change in one push is green when its gates are", judge(pushed(main)), "")
        _commit(repo, {"README.md": "r2\n"}, "a text on top")
        last = pushed(source)
        for name in ("bench-gate.yml", "crypto-vectors.yml"):
            check(f"a source change, then a push of a text: red without {name}", judge(last), f"{name} did not run")
        check("the same landing with both gates run by hand is green", judge(last + by_hand()), "")
        check("a red run by hand is red", judge(last + by_hand("failure")), "bench-gate.yml is failure")
        check("a run by hand on another branch does not count", judge(last + by_hand(branch="x")), "bench-gate.yml did not run")
        check("a run of a pull request does not count", judge(last + [_run(103, "bench-gate.yml", event="pull_request")]), "did not run")
        lost = [r for r in last if not r["path"].endswith("docs-claims.yml")] + by_hand()
        check("a run by hand does not stand for a workflow of the manifest",
              judge(lost + [_run(104, "docs-claims.yml", event="workflow_dispatch")]), "docs-claims.yml did not run")
        docs = [r | {"conclusion": "failure"} if r["path"].endswith("docs-claims.yml") else r for r in last]
        check("a green run by hand does not hide a red run of a push",
              judge(docs + by_hand() + [_run(104, "docs-claims.yml", event="workflow_dispatch")]), "docs-claims.yml is failure")


def self_test() -> int:
    bad = []

    def check(name: str, got, want) -> None:
        held = want in got if isinstance(want, str) and want else got == want
        print(f"[{'PASS' if held else 'FAIL'}] {name}" + ("" if held else f": got {got!r}, want {want!r}"))
        bad.extend([] if held else [name])

    line_cases(check)
    ready_cases(check)
    filter_cases(check)
    two_push_cases(check)
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["rust-lines"]:
            return run_rust_lines(argv[1:])
        if argv == ["ready"]:
            return run_ready()
        if argv == ["self-test"]:
            return self_test()
    except (Refused, green.Blocked, KeyError, ValueError, OSError) as exc:
        print(f"[FAIL] landing rules, not measured: {type(exc).__name__}: {exc}")
        return 1
    print("usage: landing_rules.py {rust-lines [--base REV]|ready|self-test}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
