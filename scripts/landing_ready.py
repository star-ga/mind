#!/usr/bin/env python3
"""What the required check `Ready` asks of the other jobs and workflows of one commit. landing_rules.py calls it.

  jobs       Each job of the run of ci.yml passed; a skipped one is not a pass.
  workflows  Each required workflow ran and passed, and so did each one that a push of the WHOLE landing to land/next
             starts. GitHub compares a paths filter with the range of one push: a second push of a text change starts no
             bench gate for the source change of the first push, and that gate would be red on main only.
  by hand    A run by hand on land/next stands for a filtered workflow that no push of this commit started, never for a
             run of a push and never for a workflow of the manifest (some of their steps judge a push only).
"""

from __future__ import annotations

import fnmatch
import re
import sys
import tempfile
import time
from pathlib import Path

import verify_ci_green as green
from check_gate_wiring import parse_on_block, triggers
from workflow_scan import blocks, scalar_list

sys.dont_write_bytecode = True

LAND = "land/next"
EVENTS = {"pull_request": ("pull_request",), "push": ("push", "workflow_dispatch"), "workflow_dispatch": ("push", "workflow_dispatch")}
PLAIN = re.compile(r"[\w./*-]+")  # what `triggers` judges as GitHub does; `**/` it does not


def needs_faults(needs: dict, jobs: list[str]) -> list[str]:
    out = [f"job `{j}`: result is {needs[j].get('result')!r}, not 'success'" for j in jobs
           if j in needs and needs[j].get("result") != "success"]
    return out + [f"job `{j}` is not in `needs:` of ready, so it did not count" for j in jobs if j not in needs]


def started_by(flows: Path, files: list[str]) -> list[str]:
    """The workflow files that one push of all these files to land/next starts. A filter that can not be judged is red."""
    out = []
    for path in sorted(flows.glob("*.y*ml")):
        text = path.read_text(encoding="utf-8")
        on = blocks(blocks(text, 0).get("on", ""), 2)
        if not on:
            raise green.Blocked(f"{path.name}: the events under `on:` can not be read")
        if "push" not in on:
            continue
        keys = blocks(on["push"], 4)
        branches = scalar_list(keys.get("branches", ""))
        filters = parse_on_block(text).get("push", {})
        odd = [p for p in [*branches, *sum(filters.values(), [])] if not PLAIN.fullmatch(p) or "**/" in p]
        if odd or [] in filters.values() or ("branches" in keys and not branches):
            raise green.Blocked(f"{path.name}: the push filter {odd or 'with no entry'} can not be judged: write plain names, `*` and `**`")
        here = any(fnmatch.fnmatchcase(LAND, b) for b in branches) if branches else "tags" not in keys or "branches-ignore" in keys
        if here and (not filters or any(triggers(f, filters) for f in files)):
            out.append(path.name)
    return out


def _sibling_runs(api, repo: str, sha: str, event: str, manifest: set[str]) -> dict[str, dict]:
    """The newest run of each other workflow of this commit, by its file. A landing reads the runs on land/next only."""
    newest: dict[str, dict] = {}
    landing = event == "push"
    for kind in EVENTS[event]:
        settled = manifest | set(newest) if landing and kind == "workflow_dispatch" else set()
        data = api(f"repos/{repo}/actions/runs?head_sha={sha}&event={kind}&per_page=100")
        if data["total_count"] != len(data["workflow_runs"]):
            raise green.Blocked(f"{data['total_count']} runs of {sha[:9]}, {len(data['workflow_runs'])} read")
        for run in data["workflow_runs"]:
            path = run["path"].split("@")[0]
            if path in settled or (landing and run["head_branch"] != LAND):
                continue
            if path.startswith(".github/workflows/") and not path.endswith("/ci.yml") and run["id"] > newest.get(path, {}).get("id", 0):
                newest[path] = run
    return newest


def sibling_faults(api, repo: str, sha: str, event: str, rows: list[tuple[str, str, str]], started: list[str],
                   wait_s: float, sleep=time.sleep, clock=time.monotonic) -> tuple[list[str], list[str]]:
    """(faults, what passed) of the other workflows of the commit. Each required or started one ran and passed; none is red."""
    if event not in EVENTS:
        return [f"event {event!r}: the other workflows of this commit can not be named"], []
    required: dict[str, list[str]] = {}
    for workflow, _, prefix in rows:
        if workflow != "ci.yml":
            required.setdefault(f".github/workflows/{workflow}", []).append(prefix)
    manifest = set(required)
    required |= {path: [] for name in started if name != "ci.yml" and (path := f".github/workflows/{name}") not in manifest}
    end = clock() + wait_s
    while True:
        runs = _sibling_runs(api, repo, sha, event, manifest)
        pending = [p for p, r in runs.items() if r["status"] != "completed"] + [p for p in required if p not in runs]
        if not pending or clock() >= end:
            break
        sleep(20)
    faults = [f"{p} did not run for this commit" + ("" if p in manifest else f", and its filter matches a file of the landing: "
              f"start it by hand on {LAND}, then re-run `Ready`") for p in required if p not in runs]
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


# --- cases of the self-test of landing_rules.py ---

def _fake_api(runs: list[dict], jobs_of: dict[int, list]):
    def api(path: str):
        if found := re.search(r"/actions/runs/(\d+)/jobs", path):
            return {"jobs": jobs_of[int(found[1])]}
        hit = [r for r in runs if f"event={r['event']}&" in path]
        return {"total_count": len(hit), "workflow_runs": hit}
    return api


def _run(i: int, workflow: str, conclusion: str | None = "success", status: str = "completed", event: str = "push",
         branch: str = LAND) -> dict:
    return {"id": i, "path": f".github/workflows/{workflow}", "conclusion": conclusion, "status": status,
            "event": event, "head_branch": branch}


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
        return "; ".join(sibling_faults(_fake_api(runs, jobs_of), "o/r", "a" * 40, event, rows, [], wait, sleep=lambda s: None)[0])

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


def filter_cases(check) -> None:
    def judge(on: str, *files: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x.yml").write_text(f"name: x\non:\n{on}\njobs:\n  x:\n", encoding="utf-8")
            try:
                return " ".join(started_by(Path(tmp), list(files)))
            except green.Blocked as exc:
                return str(exc)

    push = "  push:\n    branches: [ main, land/next ]"
    paths, ignored = f"{push}\n    paths:\n      - 'src/**'", f"{push}\n    paths-ignore:\n      - '**.md'"
    for name, on, files, want in (
            ("no filter", push, ("a.md",), "x.yml"), ("no filter and no changed file", push, (), "x.yml"),
            ("a file of `paths`", paths, ("a.md", "src/b/c.rs"), "x.yml"), ("no file of `paths`", paths, ("a.md",), ""),
            ("a file outside `paths-ignore`", ignored, ("docs/a.md", "b.rs"), "x.yml"), ("only ignored files", ignored, ("docs/a.md",), ""),
            ("a push with no branches", "  push:", ("a",), "x.yml"), ("a branch pattern", "  push:\n    branches:\n      - 'land/**'", ("a",), "x.yml"),
            ("main alone", "  push:\n    branches: [ main ]", ("a",), ""), ("tags alone", "  push:\n    tags:\n      - 'v*'", ("a",), ""),
            ("a pull request alone", "  pull_request:", ("a",), "")):
        check(f"started by a push to land/next, {name}: {'yes' if want else 'no'}", judge(on, *files), want)
    for name, on in (("a `!` pattern", f"{paths}\n      - '!src/a/**'"), ("a `**/` pattern", paths.replace("src/**", "**/x.rs")),
                     ("a comment behind a pattern", paths + "  # why"), ("a list that is not indented", paths.replace("      - ", "    - "))):
        check(f"a filter with {name} is red, not unmatched", judge(on, "src/a.rs"), "can not be judged")
