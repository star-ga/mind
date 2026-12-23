#!/usr/bin/env python3
"""Does this commit on main already have a complete green run of this exact tree? Then ci.yml skips its long jobs.

A fast-forward landing gives main the head commit H of a pull request whose run of ci.yml has passed. The run on main would
run the same matrix again. Job `prior_run` runs this script first. The three jobs of LONG run in full unless it names a run.

A pull request run tests refs/pull/N/merge, a merge commit M of H into main, not H. So the SHA is no proof and the TREE is:
  1. the run: ci.yml, event pull_request, this repository, head_sha H, completed, success;
  2. its jobs: each one `success` (a skipped, cancelled or missing one is not), and each ci.yml row of
     .github/required-ci-jobs.tsv has a job;
  3. M: the 40 hex digits that end the names of its `cross-substrate-evidence-*` artifacts (github.sha of that run), one value;
  4. the commit object M of GitHub: two parents, the second is H, and its tree is the tree of this checkout.
An equal tree is equal in each file, so also in ci.yml, the tests and the manifest. Everything else gives no run number: no run,
an API error, a truncated list, any other event or branch. Then every job runs. The script never fails the job for that reason.

This is no release evidence: scripts/verify_ci_green.py does not read it. A run with skipped jobs has no success for them, so the
release gate blocks the commit until a full run exists (`gh workflow run ci.yml --ref <branch>` always runs every job).
scripts/ci_parts.py calls `wiring_problems` and `self_test`.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

import verify_ci_green as green
from workflow_scan import blocks, workflow_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "mindc_mind"))
from _selfhost_sources import start_child  # noqa: E402  the one process start of the harness

WORKFLOW = "ci.yml"
LONG = ("build_test", "mindcraft_self_host", "executable_semantics_tier")
JOB = "prior_run"
KEYS = ["name", "outputs", "permissions", "runs-on", "steps", "timeout-minutes"]
OUTPUTS = "      run: ${{ steps.prior.outputs.run }}"
STEP = """name: Look for a complete green run of this tree
        id: prior
        env:
          GH_TOKEN: ${{ github.token }}
        run: python3 scripts/ci_prior_run.py"""
NEEDS, COND = JOB, "${{ !cancelled() && !needs.prior_run.outputs.run }}"
EVIDENCE = re.compile(r"cross-substrate-evidence-.*-([0-9a-f]{40})")


def _page(api, path: str, key: str) -> list[dict]:
    """The whole list, or an error: a truncated page is no list."""
    data = api(path)
    if data["total_count"] != len(data[key]):
        raise green.Blocked(f"{path}: {data['total_count']} entries, {len(data[key])} read")
    return data[key]


def why_not(api, repo: str, sha: str, tree: str, run: dict, prefixes: list[str]) -> str:
    """The first reason why `run` does not prove this tree, or an empty text."""
    base = f"repos/{repo}/actions/runs/{run['id']}"
    want = {"path": f".github/workflows/{WORKFLOW}", "event": "pull_request", "head_sha": sha, "status": "completed", "conclusion": "success"}
    for key, value in want.items():
        if run.get(key) != value:
            return f"{key} is {run.get(key)!r}, not {value!r}"
    if (run.get("head_repository") or {}).get("full_name") != repo:
        return "it comes from another repository"
    jobs = _page(api, f"{base}/jobs?per_page=100", "jobs")
    if bad := [j["name"] for j in jobs if j.get("conclusion") != "success"]:
        return f"{len(bad)} job(s) are not a success, first {bad[0]!r}"
    if gone := [p for p in prefixes if not any(j["name"].startswith(p) for j in jobs)]:
        return f"it has no job {gone[0]!r}"
    merges = {m[1] for a in _page(api, f"{base}/artifacts?per_page=100", "artifacts") if (m := EVIDENCE.fullmatch(a["name"]))}
    if len(merges) != 1:
        return f"its evidence names {len(merges)} tested commits, not one"
    commit = api(f"repos/{repo}/git/commits/{merges.pop()}")
    if [p["sha"] for p in commit["parents"]][1:] != [sha]:
        return "the commit that it tested is no merge of this commit into main"
    return "" if commit["tree"]["sha"] == tree else f"it tested the tree {commit['tree']['sha'][:12]}, this is {tree[:12]}"


def find(api, repo: str, sha: str, tree: str, prefixes: list[str], event: str, ref: str) -> tuple[str, list[str]]:
    """(the number of the run that proves this tree or an empty text, what was looked at)."""
    if (event, ref) != ("push", "refs/heads/main"):
        return "", [f"{event} on {ref}: only a push to main can reuse a run"]
    notes = []
    try:
        for run in _page(api, f"repos/{repo}/actions/workflows/{WORKFLOW}/runs?head_sha={sha}&event=pull_request&per_page=100", "workflow_runs"):
            reason = why_not(api, repo, sha, tree, run, prefixes)
            if not reason:
                return str(run["id"]), notes
            notes.append(f"run {run['id']}: {reason}")
    except (green.Blocked, KeyError, TypeError, ValueError, OSError) as exc:
        return "", [*notes, f"no usable answer of the API: {type(exc).__name__}: {exc}"]
    return "", notes or ["no pull request run of this commit"]


def wiring_problems(ci: Path) -> list[str]:
    """Only the jobs of LONG read the answer, each in the one accepted form. Every other job always runs."""
    out, jobs = [], workflow_jobs(ci)
    for name, body in jobs.items():
        keys = {k: v.split("#")[0].strip() for k, v in blocks(body, 4).items()}
        if name in LONG and (keys.get("needs"), keys.get("if")) != (NEEDS, COND):
            out.append(f"job {name}: want `needs: {NEEDS}` and `if: {COND}`, has {keys.get('needs')!r} and {keys.get('if')!r}")
        if name not in LONG and f"needs.{JOB}" in body:
            out.append(f"job {name} reads the prior run; only {', '.join(LONG)} may skip")
    code = "\n".join(ln.rstrip() for ln in jobs.get(JOB, "").splitlines() if ln.strip() and not ln.lstrip().startswith("#"))
    keys = blocks(code, 4)
    steps = [s.rstrip() for s in re.split(r"^      - ", keys.get("steps", ""), flags=re.M)[1:]]
    if (sorted(keys) != KEYS or keys["outputs"].strip("\n") != OUTPUTS or len(steps) != 2 or steps[1] != STEP
            or not re.fullmatch(r"name: Checkout\n        uses: actions/checkout@[0-9a-f]{40}(?: #.*)?", steps[0])):
        out.append(f"job {JOB} is not the checkout and the one step that runs scripts/ci_prior_run.py, with the output of that step")
    return out


def _fake_api(sha: str, ours: str, **change):
    """An API with one complete green pull request run of the tree; `change` breaks one answer."""
    repo, merge = "o/r", "b" * 40
    names = change.get("jobs") or [("One (x)", "success"), ("Two", "success")]
    run = {"id": 7, "path": ".github/workflows/ci.yml", "event": "pull_request", "head_sha": sha, "status": "completed",
           "conclusion": "success", "head_repository": {"full_name": repo}, **change.get("run", {})}
    runs = [] if change.get("no_run") else [run]
    arts = change.get("artifacts", [f"cross-substrate-evidence-avx2-llvm20-{merge}", f"cross-substrate-evidence-neon-llvm23-{merge}", "other"])
    answers = {f"repos/{repo}/actions/workflows/ci.yml/runs?head_sha={sha}&event=pull_request&per_page=100": {"total_count": len(runs), "workflow_runs": runs},
               f"repos/{repo}/actions/runs/7/jobs?per_page=100": {"total_count": len(names) + change.get("unread", 0),
                                                                  "jobs": [{"name": n, "conclusion": c} for n, c in names]},
               f"repos/{repo}/actions/runs/7/artifacts?per_page=100": {"total_count": len(arts), "artifacts": [{"name": a} for a in arts]},
               f"repos/{repo}/git/commits/{merge}": {"tree": {"sha": change.get("tree", ours)}, "parents": [{"sha": p} for p in change.get("parents", ["c" * 40, sha])]}}

    def api(path: str):
        if change.get("down"):
            raise green.Blocked("GitHub API call failed")
        return answers[path]
    return api


def _fake(**change):
    api = _fake_api("a" * 40, "T", **change)
    return lambda event="push", ref="refs/heads/main": find(api, "o/r", "a" * 40, "T", ["One (", "Two"], event, ref)


def _main_output(jobs: list[tuple[str, str]], event: str, ref: str, **change) -> str:
    """What `main` writes to GITHUB_OUTPUT on this checkout, with the API above and these jobs in the run."""
    git = lambda what: start_child(["git", "rev-parse", what], capture_output=True, text=True, check=True).stdout.strip()
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "output"
        env = {"GITHUB_REPOSITORY": "o/r", "GITHUB_EVENT_NAME": event, "GITHUB_REF": ref, "GITHUB_OUTPUT": str(out), "GITHUB_STEP_SUMMARY": ""}
        api = _fake_api(git("HEAD"), git("HEAD^{tree}"), jobs=jobs, **change)
        with mock.patch.dict(os.environ, env), mock.patch.object(green, "gh_api", api), contextlib.redirect_stdout(io.StringIO()):
            main()
        return out.read_text(encoding="utf-8")


def self_test(check, ci: Path) -> None:
    """`check(name, got, want)`: the green control first, then one planted fault for each reason."""
    check("a complete green pull request run of this tree is named", _fake()(), ("7", []))
    for name, change, want in (
            ("a red job", {"jobs": [("One (x)", "failure"), ("Two", "success")]}, "not a success, first 'One (x)'"),
            ("a skipped job", {"jobs": [("One (x)", "success"), ("Two", "skipped")]}, "not a success, first 'Two'"),
            ("a missing job", {"jobs": [("One (x)", "success")]}, "no job 'Two'"),
            ("another tree", {"tree": "U"}, "it tested the tree U"),
            ("a merge of another commit", {"parents": ["c" * 40, "d" * 40]}, "no merge of this commit"),
            ("a commit with one parent", {"parents": ["a" * 40]}, "no merge of this commit"),
            ("no evidence of the tested commit", {"artifacts": ["other"]}, "names 0 tested commits"),
            ("evidence of two tested commits", {"artifacts": ["cross-substrate-evidence-a-" + "b" * 40, "cross-substrate-evidence-a-" + "e" * 40]}, "names 2 tested"),
            ("a cancelled run", {"run": {"conclusion": "cancelled"}}, "conclusion is 'cancelled'"),
            ("a run of the event push", {"run": {"event": "push"}}, "event is 'push'"),
            ("a run in flight", {"run": {"status": "in_progress"}}, "status is 'in_progress'"),
            ("a run of another SHA", {"run": {"head_sha": "f" * 40}}, "head_sha is"),
            ("another workflow file", {"run": {"path": ".github/workflows/x.yml"}}, "path is"),
            ("a fork", {"run": {"head_repository": {"full_name": "x/r"}}}, "another repository"),
            ("a job list that is cut", {"unread": 1}, "3 entries, 2 read"),
            ("no run", {"no_run": True}, "no pull request run"),
            ("an API that does not answer", {"down": True}, "no usable answer")):
        got, notes = _fake(**change)()
        check(f"prior run, {name}: every job runs", (got, want in " ".join(notes)), ("", True))
    for event, ref in (("pull_request", "refs/pull/1/merge"), ("workflow_dispatch", "refs/heads/main"), ("push", "refs/tags/v1.0.0")):
        check(f"prior run, {event} on {ref}: every job runs", _fake()(event, ref)[0], "")
    every = [(p + "x", "success") for w, j, p in green.required_jobs(green.MANIFEST, WORKFLOW) if w == WORKFLOW]
    lost = [j for j in every if not j[0].startswith("Build & Test")]
    for name, jobs, event, ref, change, want in (
            ("a complete run", every, "push", "refs/heads/main", {}, "run=7\n"), ("a missing job", lost, "push", "refs/heads/main", {}, "run=\n"),
            ("a manual start", every, "workflow_dispatch", "refs/heads/main", {}, "run=\n"), ("another branch", every, "push", "refs/heads/x", {}, "run=\n"),
            ("another tree", every, "push", "refs/heads/main", {"tree": "U"}, "run=\n")):
        check(f"the output of the script, {name}", _main_output(jobs, event, ref, **change), want)
    # The release gate, unchanged, on a run on main whose long jobs were skipped: a skipped job is no success.
    real, rows = green.gh_api, [(j, p) for w, j, p in green.required_jobs(green.MANIFEST, WORKFLOW) if w == WORKFLOW]
    for name, skipped, want in (("with the long jobs skipped is BLOCKED", LONG, True), ("with every job run is allowed", (), False)):
        jobs = [{"name": p + "x", "conclusion": "skipped" if j in skipped else "success"} for j, p in rows]
        green.gh_api = lambda path, jobs=jobs: {"jobs": jobs, "total_count": len(jobs)}
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                green.check_required_jobs("o/r", {"id": 1}, rows)
            blocked = False
        except green.Blocked as exc:
            blocked = all(j in str(exc) for j in skipped)
        finally:
            green.gh_api = real
        check(f"the release gate: a run {name}", blocked, want)
    text = ci.read_text(encoding="utf-8")
    check("the real ci.yml reads the prior run in the long jobs only", wiring_problems(ci), [])
    for name, old, new, want in (
            ("a long job with a wider condition", f"    if: {COND}\n", "    if: ${{ !needs.prior_run.outputs.run && true }}\n", "job build_test: want"),
            ("a short job that skips too", "\n  sdlc_integrity:\n", "\n  sdlc_integrity:\n    if: ${{ !needs.prior_run.outputs.run }}\n", "job sdlc_integrity reads"),
            ("the script call lost", "run: python3 scripts/ci_prior_run.py", "run: echo run=1 >> $GITHUB_OUTPUT", "job prior_run is not"),
            ("the output is another value", "run: ${{ steps.prior.outputs.run }}", "run: ${{ github.run_id }}", "job prior_run is not"),
            ("the id on another step", "        id: prior\n", "", "job prior_run is not"),
            ("a third step", "        run: python3 scripts/ci_prior_run.py\n", "        run: python3 scripts/ci_prior_run.py\n      - run: echo x\n", "job prior_run is not")):
        assert old in text, old
        with tempfile.TemporaryDirectory() as td:
            planted = Path(td) / WORKFLOW
            planted.write_text(text.replace(old, new, 1), encoding="utf-8")
            check(f"planted fault, {name}: red", want in "\n".join(wiring_problems(planted)), True)


def main() -> int:
    env = os.environ
    git = lambda *a: start_child(["git", "rev-parse", *a], capture_output=True, text=True, check=True).stdout.strip()
    sha, tree = git("HEAD"), git("HEAD^{tree}")
    prefixes = [p for w, j, p in green.required_jobs(green.MANIFEST, WORKFLOW) if w == WORKFLOW and j != JOB]
    run, notes = find(green.gh_api, env["GITHUB_REPOSITORY"], sha, tree, prefixes, env["GITHUB_EVENT_NAME"], env["GITHUB_REF"])
    print("\n".join(notes))
    text = (f"Long jobs skipped: run {run} passed every job on the same tree {tree}: {env.get('GITHUB_SERVER_URL', '')}/{env['GITHUB_REPOSITORY']}/actions/runs/{run}"
            if run else f"Every job runs: no complete green pull request run of the tree {tree}.")
    print(f"::notice title=Prior run::{text}")
    for name, line in (("GITHUB_STEP_SUMMARY", text), ("GITHUB_OUTPUT", f"run={run}")):
        if env.get(name):
            with open(env[name], "a", encoding="utf-8") as out:
                out.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
