#!/usr/bin/env python3
"""The two rules that a landing on main meets before the push.

  rust-lines  The Rust lines of src and of tests are at most those of the parent, the main tip that the landing goes on.
              src is src/, build.rs and build_support/. A number of .github/rust-line-limit.tsv goes up only in a commit
              that changes that file alone, never above the count of the tag v0.10.8; the landing that holds that commit
              may grow up to it. Job docs-claims runs this (docs-claims.yml).
  ready       The one required check of main (job `ready` of ci.yml): each job of the run passed, a skipped one is not
              a pass, and each required workflow of the commit ran and passed.

`rust-lines [--base REV]`, `ready`, `self-test` (each rule is red on a planted change). A thing that can not be read is red.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import verify_ci_green as green
from workflow_scan import blocks, scalar_list, workflow_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "mindc_mind"))
from _selfhost_sources import start_child  # noqa: E402  the one process start of the harness

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
LIMIT = ".github/rust-line-limit.tsv"
CEILING_TAG = "v0.10.8"
TREES = {"src": (":(glob)src/**/*.rs", "build.rs", ":(glob)build_support/**/*.rs"), "tests": (":(glob)tests/**/*.rs",)}
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
RUN_LINE = "run: python3 scripts/run_gate.py scripts/landing_rules.py ready"
NEEDS_LINE = "NEEDS: ${{ toJSON(needs) }}"
EVENTS = {"pull_request": ("pull_request",), "push": ("push",), "workflow_dispatch": ("push", "workflow_dispatch")}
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
        commit_of(root, "HEAD^2")  # the checkout is the merge into main; its first parent is main
        return commit_of(root, "HEAD^1")
    if (event, ref) == ("push", "refs/heads/main"):
        return commit_of(root, env.get("BEFORE") or "no-before-of-this-push")
    main, head = commit_of(root, "refs/remotes/origin/main"), commit_of(root, "HEAD")
    if git(root, "merge-base", main, head) != main:
        raise Refused(f"HEAD {head[:9]} is not on top of origin/main {main[:9]}: main can not be fast-forwarded to it")
    return commit_of(root, "HEAD^1") if main == head and event != "push" else main


def line_faults(root: Path, base: str, head: str = "HEAD") -> tuple[list[str], list[str]]:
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
            if n > (most := lines_added(root, EMPTY_TREE, tagged, tree)):
                faults.append(f"{LIMIT}: {tree} {n} is above {most}, the count of the tag {CEILING_TAG}")
    for tree in TREES:
        delta = lines_added(root, base, head, tree)
        report.append(f"Rust lines of {tree}: {delta:+d} against the parent {base[:9]}")
        if delta > 0 and not (new[tree] > old[tree] and lines_added(root, EMPTY_TREE, head, tree) <= new[tree]):
            faults.append(f"{tree} has {delta} more Rust lines than its parent {base[:9]}: take out as many, or a commit "
                          f"that changes {LIMIT} alone raises the number (at most the count of {CEILING_TAG})")
    return faults, report


def needs_faults(needs: dict, jobs: list[str]) -> list[str]:
    out = [f"job `{j}`: result is {needs[j].get('result')!r}, not 'success'" for j in jobs
           if j in needs and needs[j].get("result") != "success"]
    return out + [f"job `{j}` is not in `needs:` of ready, so it did not count" for j in jobs if j not in needs]


def _sibling_runs(api, repo: str, sha: str, events: tuple[str, ...]) -> dict[str, dict]:
    """The newest run of each other workflow of this commit, by its file."""
    newest: dict[str, dict] = {}
    for event in events:
        data = api(f"repos/{repo}/actions/runs?head_sha={sha}&event={event}&per_page=100")
        if data["total_count"] != len(data["workflow_runs"]):
            raise Refused(f"{data['total_count']} runs of {sha[:9]}, {len(data['workflow_runs'])} read")
        for run in data["workflow_runs"]:
            path = run["path"].split("@")[0]
            if path.startswith(".github/workflows/") and not path.endswith("/ci.yml") and run["id"] > newest.get(path, {}).get("id", 0):
                newest[path] = run
    return newest


def sibling_faults(api, repo: str, sha: str, event: str, rows: list[tuple[str, str, str]], wait_s: float,
                   sleep=time.sleep, clock=time.monotonic) -> tuple[list[str], list[str]]:
    """(faults, what passed) of the other workflows of the commit. Each required one ran and passed; none is red."""
    if event not in EVENTS:
        return [f"event {event!r}: the other workflows of this commit can not be named"], []
    required: dict[str, list[str]] = {}
    for workflow, _, prefix in rows:
        if workflow != "ci.yml":
            required.setdefault(f".github/workflows/{workflow}", []).append(prefix)
    end = clock() + wait_s
    while True:
        runs = _sibling_runs(api, repo, sha, EVENTS[event])
        pending = [p for p, r in runs.items() if r["status"] != "completed"] + [p for p in required if p not in runs]
        if not pending or clock() >= end:
            break
        sleep(20)
    faults = [f"{p} did not run for this commit" for p in required if p not in runs]
    passed = []
    for path, run in sorted(runs.items()):
        if run["status"] != "completed":
            faults.append(f"{path} has not finished (run {run['id']}): re-run `Ready` when it has")
        elif run["conclusion"] in green.RED or (path in required and run["conclusion"] != "success"):
            faults.append(f"{path} is {run['conclusion']} (run {run['id']})")
        elif path in required:
            jobs = api(f"repos/{repo}/actions/runs/{run['id']}/jobs?per_page=100")["jobs"]
            good = [j["name"] for j in jobs if j.get("conclusion") == "success"]
            gone = [p for p in required[path] if not any(n.startswith(p) for n in good)]
            faults += [f"{path}: the job `{p}` did not run or did not pass" for p in gone]
            passed += [] if gone else [f"{path} passed (run {run['id']})"]
    return faults, passed


def ready_wiring_faults(ci: Path) -> list[str]:
    """What the file ci.yml must hold so that `ready` judges every job, on the commit that main gets."""
    text = ci.read_text(encoding="utf-8")
    jobs = workflow_jobs(ci)
    if "ready" not in jobs:
        return ["ci.yml has no job `ready`"]
    keys = blocks(jobs["ready"], 4)
    lines = [ln.strip() for ln in jobs["ready"].splitlines()]
    faults = []
    others = sorted(j for j in jobs if j != "ready")
    if (have := sorted(scalar_list(keys.get("needs", "")))) != others:
        faults.append(f"`needs:` of ready lacks {sorted(set(others) - set(have))} and names {sorted(set(have) - set(others))}")
    if keys.get("if", "").split("#")[0].strip() != "${{ always() }}":
        faults.append("job ready must have `if: ${{ always() }}`, or a red job before it skips it")
    faults += [f"job ready has no line `{want}`" for want in (RUN_LINE, NEEDS_LINE) if want not in lines]
    faults += [f"job `{j}` has `continue-on-error`: a red job would read as a success" for j, body in jobs.items()
               if re.search(r"^    continue-on-error:", body, re.M)]
    on = blocks(blocks(text, 0).get("on", ""), 2)
    if "land/next" not in on.get("push", "") or "pull_request" not in on:
        faults.append("ci.yml must run on a push to land/next and on a pull request")
    faults += [f"ci.yml filters `{event}` by paths: a commit with no run has no required check"
               for event in ("push", "pull_request") if re.search(r"^\s+paths(-ignore)?:", on.get(event, ""), re.M)]
    return faults


def run_ready() -> int:
    env = os.environ
    jobs = [j for j in workflow_jobs(CI) if j != "ready"]
    needs = json.loads(env["NEEDS"])
    faults = needs_faults(needs, jobs) + ready_wiring_faults(CI)
    for job in jobs:
        if needs.get(job, {}).get("result") == "success":
            print(f"[PASS] job {job}")
    rows = green.required_jobs(green.MANIFEST, "ci.yml")
    more, passed = sibling_faults(green.gh_api, env["GITHUB_REPOSITORY"], env["HEAD_SHA"], env["GITHUB_EVENT_NAME"], rows, WAIT_S)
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

def _commit(repo: Path, files: dict[str, str], message: str) -> str:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@t.invalid", "-c", "commit.gpgsign=false",
        "-c", "core.hooksPath=/dev/null", "commit", "-q", "--allow-empty", "-m", message)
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

        def judge(*commits: dict[str, str], base: str = small) -> str:
            git(repo, "checkout", "-q", "--detach", base)
            for n, files in enumerate(commits):
                _commit(repo, files, f"c{n}")
            return "; ".join(line_faults(repo, base)[0])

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
        git(repo, "update-ref", "refs/remotes/origin/main", _commit(repo, {"README": "z\n"}, "main moved"))
        git(repo, "checkout", "-q", "--detach", head)
        check("a commit that is not on top of main is red", _refused(lambda: base_of(repo, push)), "not on top of")


def _fake_api(runs: list[dict], jobs_of: dict[int, list]):
    def api(path: str):
        if found := re.search(r"/actions/runs/(\d+)/jobs", path):
            return {"jobs": jobs_of[int(found[1])]}
        hit = [r for r in runs if f"event={r['event']}&" in path]
        return {"total_count": len(hit), "workflow_runs": hit}
    return api


def _run(i: int, workflow: str, conclusion: str | None = "success", status: str = "completed", event: str = "push") -> dict:
    return {"id": i, "path": f".github/workflows/{workflow}", "conclusion": conclusion, "status": status, "event": event}


def ready_cases(check) -> None:
    jobs = ["one", "two"]
    good = {j: {"result": "success"} for j in jobs}
    check("every job a success is green", needs_faults(good, jobs), [])
    for result in ("skipped", "failure", "cancelled"):
        check(f"a {result} job is red", "; ".join(needs_faults(good | {"two": {"result": result}}, jobs)), f"'{result}'")
    check("a job outside `needs:` is red", "; ".join(needs_faults({"one": good["one"]}, jobs)), "did not count")
    rows = [("ci.yml", "one", "One"), ("docs-claims.yml", "docs", "Docs")]
    ok = {1: [{"name": "Docs", "conclusion": "success"}]}

    def judge(runs, jobs_of=ok, event="push", wait=0) -> str:
        return "; ".join(sibling_faults(_fake_api(runs, jobs_of), "o/r", "a" * 40, event, rows, wait, sleep=lambda s: None)[0])

    docs = _run(1, "docs-claims.yml")
    check("the required workflow green is green", judge([docs, _run(2, "ci.yml", None, "in_progress")]), "")
    check("a required workflow with no run is red", judge([]), "did not run")
    check("a red required workflow is red", judge([_run(1, "docs-claims.yml", "failure")]), "is failure")
    check("a skipped required workflow is red", judge([_run(1, "docs-claims.yml", "skipped")]), "is skipped")
    check("a required job that was skipped is red", judge([docs], {1: [{"name": "Docs", "conclusion": "skipped"}]}), "did not run or did not pass")
    check("a red workflow that is not required is red", judge([docs, _run(3, "bench-gate.yml", "failure")]), "bench-gate.yml is failure")
    check("a run that has not finished is red", judge([docs, _run(3, "bench-gate.yml", None, "in_progress")]), "has not finished")
    check("a newer red run of one workflow counts", judge([docs, _run(4, "docs-claims.yml", "failure")]), "is failure")
    check("a pull request reads the pull request runs", judge([docs], event="pull_request"), "did not run")
    check("an event with no runs to name is red", judge([docs], event="schedule"), "can not be named")


def wiring_cases(check) -> None:
    text = CI.read_text(encoding="utf-8")
    check("the real ci.yml is wired", ready_wiring_faults(CI), [])
    plants = (("a job outside needs", "needs: [prior_run, ", "needs: [", "lacks ['prior_run']"),
              ("ready without always()", "    if: ${{ always() }}\n    runs-on", "    runs-on", "always()"),
              ("the script call lost", RUN_LINE, "run: echo ok", "no line"),
              ("a job that may fail", "  format:\n", "  format:\n    continue-on-error: true\n", "continue-on-error"),
              ("no run on land/next", "branches: [ land/next ]", "branches: [ main ]", "push to land/next"),
              ("a paths filter", "  pull_request:\n", "  pull_request:\n    paths-ignore:\n      - 'docs/**'\n", "by paths"))
    for name, old, new, want in plants:
        assert old in text, old
        with tempfile.TemporaryDirectory() as tmp:
            planted = Path(tmp) / "ci.yml"
            planted.write_text(text.replace(old, new, 1), encoding="utf-8")
            check(f"planted, {name}: red", "; ".join(ready_wiring_faults(planted)), want)


def self_test() -> int:
    bad = []

    def check(name: str, got, want) -> None:
        held = want in got if isinstance(want, str) and want else got == want
        print(f"[{'PASS' if held else 'FAIL'}] {name}" + ("" if held else f": got {got!r}, want {want!r}"))
        bad.extend([] if held else [name])

    line_cases(check)
    ready_cases(check)
    wiring_cases(check)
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
