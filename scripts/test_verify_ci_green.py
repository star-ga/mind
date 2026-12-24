#!/usr/bin/env python3
"""Self-test for scripts/verify_ci_green.py, the release gate, on canned GitHub API answers.

The gate decides from the run list that the API returns for the release commit. Each case
below replaces `gh_api` with an in-process stub that answers like the API does: it honours
the `event=`, `per_page=` and `page=` query parameters and reports `total_count`. No network,
no `gh` binary, no subprocess.

What the cases hold:
  * a `pull_request` run on the release commit is never evidence and never a stop: any
    account can open a pull request whose head is that commit, so a cancelled, failed or
    approval-pending run of one must not block a release, and many of them must not hide
    the green push run;
  * the newest push or dispatch run of a required workflow decides: an older green run does
    not stand against a newer red or in-flight run of the same commit;
  * a run list that cannot be read in full blocks (fail closed), and a red push sibling
    still blocks;
  * the tag names the commit of the checkout that the other steps of the gate job judge.

Run: ``python3 scripts/test_verify_ci_green.py`` (no third-party deps).
"""

from __future__ import annotations

import contextlib
import io
import re
import sys

import verify_ci_green as v

REPO = "star-ga/mind"
SHA = "a" * 40
ROWS = v.required_jobs(v.MANIFEST, "ci.yml")
GATED = sorted({w for w, _, _ in ROWS})


def run(i: int, wf: str, event: str = "push", concl: str | None = "success",
        repo: str = REPO, status: str = "completed", branch: str = "main") -> dict:
    return {"id": i, "path": f".github/workflows/{wf}", "event": event, "status": status,
            "conclusion": concl, "head_repository": {"full_name": repo},
            "head_branch": branch, "head_sha": SHA, "html_url": ""}


def pr(i: int, wf: str, concl: str = "success", repo: str = REPO) -> dict:
    return run(i, wf, event="pull_request", concl=concl, repo=repo, branch="feature")


def base_runs() -> list[dict]:
    """One green push run per gated workflow (ids 1..n) and a green push sibling."""
    return [run(i + 1, w) for i, w in enumerate(GATED)] + [run(50, "link-check.yml")]


def stub(runs: list[dict], drop_page: int | None = None):
    """A `gh_api` stand-in over `runs`. `drop_page` answers that page empty (an API hiccup)."""
    by_id = {r["id"]: r for r in runs}

    def answer(runs_in: list[dict], query: str) -> dict:
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        hit = [r for r in runs_in if r["head_sha"] == params.get("head_sha", SHA)]
        if "event" in params:
            hit = [r for r in hit if r["event"] == params["event"]]
        hit.sort(key=lambda r: -r["id"])
        size, page = int(params.get("per_page", 30)), int(params.get("page", 1))
        batch = [] if page == drop_page else hit[(page - 1) * size: page * size]
        return {"total_count": len(hit), "workflow_runs": batch}

    def gh_api(path: str) -> object:
        route, _, query = path.partition("?")
        if "/git/ref/tags/" in route:
            return {"object": {"type": "commit", "sha": SHA}}
        m = re.search(r"/actions/workflows/([^/]+)/runs$", route)
        if m:
            return answer([r for r in runs if r["path"].endswith("/" + m.group(1))], query)
        if route.endswith("/actions/runs"):
            return answer(runs, query)
        m = re.search(r"/actions/runs/(\d+)/jobs$", route)
        if m:
            wf = by_id[int(m.group(1))]["path"].rsplit("/", 1)[1]
            jobs = [{"name": prefix + " (x)", "conclusion": "success"} for w, _, prefix in ROWS if w == wf]
            return {"total_count": len(jobs), "jobs": jobs}
        raise AssertionError(f"stub gh_api: unexpected path {path!r}")

    return gh_api


def verdict(runs: list[dict], head: str = SHA, flags: tuple[str, ...] = (), **kw) -> tuple[str, str]:
    v.gh_api = stub(runs, **kw)
    v.judged_commit = lambda: head
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = v.main(["--repo", REPO, "--ref", "v9.9.9", *flags])
    text = out.getvalue() + err.getvalue()
    return ("ALLOWED" if rc == 0 else "BLOCKED"), text.strip().splitlines()[-1][:160]


def named_run(runs: list[dict]) -> str:
    """The `run=` line of an allowed release: release.yml publishes the files of that run."""
    v.gh_api = stub(runs)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        v.main(["--repo", REPO, "--ref", "v9.9.9"])
    return next((ln for ln in out.getvalue().splitlines() if ln.startswith("run=")), "")


CASES = [
    ("control: every gate green", [], {}, "ALLOWED"),
    ("the tag names another commit than the checkout", [], {"head": "b" * 40}, "BLOCKED"),
    ("a local replay with no checkout to compare", [], {"head": ""}, "ALLOWED"),
    ("the second read of a tag that did not move", [], {"flags": ("--tag-only",)}, "ALLOWED"),
    ("the second read of a tag that moved", [], {"flags": ("--tag-only",), "head": "b" * 40}, "BLOCKED"),
    ("a second read with no checkout to compare", [], {"flags": ("--tag-only",), "head": ""}, "BLOCKED"),
    ("control: red push sibling", [run(60, "bench-gate.yml", concl="failure")], {}, "BLOCKED"),
    ("control: red dispatch sibling", [run(61, "bench-gate.yml", "workflow_dispatch", "failure")], {}, "BLOCKED"),
    ("cancelled pull_request run of a sibling", [pr(99, "pr-review.yml", "cancelled")], {}, "ALLOWED"),
    ("failed pull_request run of a sibling", [pr(97, "pr-review.yml", "failure")], {}, "ALLOWED"),
    ("fork pull_request run awaiting approval", [pr(98, "link-check.yml", "action_required", "outsider/mind")], {}, "ALLOWED"),
    ("100 pull_request runs of ci.yml on the commit", [pr(1000 + i, "ci.yml") for i in range(100)], {}, "ALLOWED"),
    ("newer red pull_request run of ci.yml", [pr(70, "ci.yml", "failure")], {}, "ALLOWED"),
    ("newer red dispatch run of ci.yml", [run(71, "ci.yml", "workflow_dispatch", "failure")], {}, "BLOCKED"),
    ("newer in-flight dispatch run of ci.yml", [run(72, "ci.yml", "workflow_dispatch", None, status="in_progress")], {}, "BLOCKED"),
    ("150 green push siblings, red one on page 2", [run(200 + i, "bench-gate.yml") for i in range(150)]
     + [run(100, "bench-gate.yml", concl="failure")], {}, "BLOCKED"),
    ("page 2 of the sibling list answers empty", [run(200 + i, "bench-gate.yml") for i in range(150)],
     {"drop_page": 2}, "BLOCKED"),
    ("over 1000 push runs on the commit", [run(2000 + i, "bench-gate.yml") for i in range(1001)], {}, "BLOCKED"),
]


def main() -> int:
    assert "ci.yml" in GATED, f"manifest names no ci.yml row: {GATED}"
    results = []
    for name, extra, kw, want in CASES:
        got, last = verdict(base_runs() + extra, **kw)
        ok = got == want
        results.append((name, ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got}, want {want} :: {last}")
    ci = base_runs()[GATED.index("ci.yml")]["id"]
    for name, runs, want in (("the tested run is the ci.yml run", base_runs(), ci),
                             ("a newer green dispatch run of ci.yml is the tested run", base_runs() + [run(80, "ci.yml", "workflow_dispatch")], 80)):
        got = named_run(runs)
        results.append((name, got == f"run={want}"))
        print(f"{'ok  ' if got == f'run={want}' else 'FAIL'} {name}: got {got!r}, want run={want}")
    for name, ok in results:
        assert ok, f"release gate verdict wrong for case: {name}"
    print(f"test_verify_ci_green: {len(results)} cases, all verdicts as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
