#!/usr/bin/env python3
"""check_workflow_hardening.py — static rules for the GitHub Actions files of this repo.

Each rule states one property of the workflow text that a reviewer cannot see on a
green Actions page. A rule reads the text only; the comment-selector rule also runs
the jq filter of the workflow over a fixed fixture (jq is on every hosted runner).

  WH1  Every remote `uses:` reference is pinned by a 40-hex commit (a tag or a branch
       such as @stable can move under us). A `docker://` reference needs @sha256.
  WH2  A job of a pull_request workflow that reads a repository secret runs only for a
       pull request whose author is an OWNER, MEMBER or COLLABORATOR.
  WH3  Such a job holds no secret in its job-level env, checks out without persisted
       credentials, installs packages in a step that holds no secret and drops the
       identity-token request variables, mints the identity token after the install,
       and runs no model CLI from the workflow text itself.
  WH4  A bot comment chosen by marker text is also chosen by the bot account: the
       selector, run over one bot comment and one visitor comment that both carry the
       marker, returns the bot comment.
  WH5  The release step fails on a missing file, never replaces a published asset,
       marks a suffixed tag (vX.Y.Z-rc1) as a prerelease, and reads each asset from
       the folder of the build leg that made it (no merged download folder).

Run: `python3 scripts/check_workflow_hardening.py` (the tree) and
`python3 scripts/check_workflow_hardening.py --self-test` (each rule goes red on a
planted defect). Both run in .github/workflows/docs-claims.yml.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

from workflow_scan import blocks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PR_REVIEW = ".github/workflows/pr-review.yml"
RELEASE = ".github/workflows/release.yml"
ALLOWED_AUTHORS = """contains(fromJSON('["OWNER","MEMBER","COLLABORATOR"]'), github.event.pull_request.author_association)"""
PRERELEASE_EXPR = "${{ contains(needs.gate.outputs.version, '-') }}"
RELEASE_ACTION = "softprops/action-gh-release@"
BOT_LOGIN = "github-actions[bot]"
MARKER_FIXTURE = "<!-- pr-review -->"

USES_RE = re.compile(r"^\s*(?:-\s+)?uses:\s*['\"]?([^\s'\"#]+)")
SHA_PIN_RE = re.compile(r"@[0-9a-f]{40}$")
BARE_SECRET_RE = re.compile(r"\$\{\{\s*(?:secrets\.[A-Za-z0-9_]+|github\.token)\s*\}\}")
REPO_SECRET_RE = re.compile(r"secrets\.(?!GITHUB_TOKEN\b)[A-Za-z0-9_]+")
INSTALL_RE = re.compile(r"\b(?:pip|npm)\s+install\b")
MINT_RE = re.compile(r"ACTIONS_ID_TOKEN_REQUEST_URL&")
JQ_RE = re.compile(r'--jq\s+"((?:[^"\\]|\\.)*)"')


def code_lines(text: str) -> list[str]:
    """The lines that are not YAML comments."""
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def steps(job_body: str) -> list[str]:
    """Text of each step of a job (comment lines dropped), in order."""
    lines = code_lines(blocks(job_body, 4).get("steps", ""))
    dash = [len(ln) - len(ln.lstrip(" ")) for ln in lines if ln.lstrip().startswith("- ")]
    if not dash:
        return []
    item = min(dash)
    out: list[list[str]] = []
    for ln in lines:
        if ln.startswith(" " * item + "- "):
            out.append([ln])
        elif out:
            out[-1].append(ln)
    return ["\n".join(s) for s in out]


def is_pull_request_workflow(text: str) -> bool:
    on = blocks(text, 0).get("on", "")
    return bool(re.search(r"\bpull_request(?:_target)?\b", "\n".join(code_lines(on))))


def secret_jobs(text: str) -> dict[str, str]:
    """Jobs of a pull_request workflow that read a repository secret."""
    if not is_pull_request_workflow(text):
        return {}
    jobs = blocks(blocks(text, 0).get("jobs", ""), 2)
    return {j: b for j, b in jobs.items() if REPO_SECRET_RE.search("\n".join(code_lines(b)))}


def wh1_pins(files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in sorted(files.items()):
        for n, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            m = USES_RE.match(line)
            if not m:
                continue
            ref = m.group(1)
            if ref.startswith("./"):
                continue
            ok = "@sha256:" in ref if ref.startswith("docker://") else bool(SHA_PIN_RE.search(ref))
            if not ok:
                bad.append(f"WH1 {rel}:{n}: `{ref}` is not pinned by a commit")
    return bad


def wh2_guard(files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in sorted(files.items()):
        for job, body in secret_jobs(text).items():
            cond = blocks(body, 4).get("if", "")
            if ALLOWED_AUTHORS not in cond:
                bad.append(f"WH2 {rel} job {job}: reads a secret on pull_request without the author test {ALLOWED_AUTHORS}")
    return bad


def wh3_secret_scope(files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in sorted(files.items()):
        for job, body in secret_jobs(text).items():
            where = f"WH3 {rel} job {job}"
            if BARE_SECRET_RE.search("\n".join(code_lines(blocks(body, 4).get("env", "")))):
                bad.append(f"{where}: a secret or the job token is in the job-level env")
            all_steps = steps(body)
            for s in all_steps:
                if "actions/checkout@" in s and not re.search(r"persist-credentials:\s*false\b", s):
                    bad.append(f"{where}: a checkout persists its credentials")
            installs = [i for i, s in enumerate(all_steps) if INSTALL_RE.search(s)]
            mints = [i for i, s in enumerate(all_steps) if MINT_RE.search(s)]
            for i in installs:
                if REPO_SECRET_RE.search(all_steps[i]) or BARE_SECRET_RE.search(all_steps[i]):
                    bad.append(f"{where}: step {i + 1} installs packages and holds a secret")
                if "unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL" not in all_steps[i]:
                    bad.append(f"{where}: step {i + 1} installs packages with the identity-token request variables set")
            if installs and mints and min(mints) < max(installs):
                bad.append(f"{where}: the identity token is minted before a package install")
            if re.search(r"\bclaude\s+-p\b", "\n".join(code_lines(body))):
                bad.append(f"{where}: the workflow text runs the model CLI itself")
    return bad


def comment_selectors(files: dict[str, str]) -> list[tuple[str, str]]:
    out = []
    for rel, text in sorted(files.items()):
        for line in code_lines(text):
            if "startswith(" in line and "--jq" in line:
                m = JQ_RE.search(line)
                if m:
                    out.append((rel, m.group(1).replace('\\"', '"')))
    return out


def run_selector(jq_filter: str, comments: list[dict]) -> str:
    if shutil.which("jq") is None:
        return "jq-missing"
    prog = jq_filter.replace("$marker", MARKER_FIXTURE)
    # The comments go to jq as a file, not as stdin bytes (the process start rule of the harness).
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "comments.json"
        data.write_text(json.dumps(comments), encoding="utf-8")
        run = subprocess.run(["jq", "-r", prog, str(data)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        return f"jq-error rc={run.returncode}"
    ids = [ln for ln in run.stdout.splitlines() if ln.strip()]
    return ids[-1] if ids else ""


def wh4_selector(files: dict[str, str]) -> list[str]:
    fixture = [
        {"id": 11, "user": {"login": BOT_LOGIN}, "body": f"{MARKER_FIXTURE}\nbot"},
        {"id": 22, "user": {"login": "a-visitor"}, "body": f"{MARKER_FIXTURE}\nvisitor"},
    ]
    found = comment_selectors(files)
    bad = []
    if PR_REVIEW in files and not any(rel == PR_REVIEW for rel, _ in found):
        bad.append(f"WH4 {PR_REVIEW}: no marker selector found (the rule would check nothing)")
    for rel, flt in found:
        got = run_selector(flt, fixture)
        if got != "11":
            bad.append(f"WH4 {rel}: the comment selector picks {got!r}, want the bot comment '11'")
    return bad


def release_step(text: str) -> str:
    jobs = blocks(blocks(text, 0).get("jobs", ""), 2)
    for body in jobs.values():
        for s in steps(body):
            if RELEASE_ACTION in s:
                return s
    return ""


def wh5_release(files: dict[str, str]) -> list[str]:
    text = files.get(RELEASE, "")
    step = release_step(text)
    if not step:
        return [f"WH5 {RELEASE}: no {RELEASE_ACTION} step found"]
    bad = []
    with_ = blocks(step.split("\n", 1)[1] if "\n" in step else "", 8).get("with", "")
    keys = blocks(with_, 10)
    for key, want in (("fail_on_unmatched_files", "true"), ("overwrite_files", "false"), ("prerelease", PRERELEASE_EXPR)):
        got = keys.get(key, "").split("\n")[0].split(" #")[0].strip()
        if got != want:
            bad.append(f"WH5 {RELEASE}: release input {key} is {got!r}, want {want!r}")
    if re.search(r"merge-multiple:\s*true\b", "\n".join(code_lines(text))):
        bad.append(f"WH5 {RELEASE}: artifacts are downloaded into one merged folder")
    listed = [ln.strip() for ln in keys.get("files", "").splitlines() if ln.strip() not in ("", "|") and not ln.strip().startswith("#")]
    if not listed:
        bad.append(f"WH5 {RELEASE}: the release step lists no files")
    for path in listed:
        m = re.fullmatch(r"artifacts/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", path)
        if not m or not m.group(2).startswith(m.group(1) + "."):
            bad.append(f"WH5 {RELEASE}: asset {path} is not read from the folder of its own build leg")
    return bad


RULES = (("WH1", wh1_pins), ("WH2", wh2_guard), ("WH3", wh3_secret_scope), ("WH4", wh4_selector), ("WH5", wh5_release))


def load(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted((root / ".github").rglob("*")):
        if path.is_file() and path.suffix in (".yml", ".yaml"):
            files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return files


def failures(files: dict[str, str]) -> dict[str, list[str]]:
    return {name: rule(files) for name, rule in RULES}


def check_tree(root: Path) -> int:
    files = load(root)
    for need in (PR_REVIEW, RELEASE):
        if need not in files:
            print(f"[FAIL] {need} is missing: the rules that read it would check nothing")
            return 1
    rc = 0
    for name, bad in failures(files).items():
        for line in bad:
            print(f"[FAIL] {line}")
        if bad:
            rc = 1
        else:
            print(f"[PASS] {name}")
    return rc


def _sub(rel: str, old: str, new: str):
    def mutate(files: dict[str, str]) -> dict[str, str]:
        if old not in files[rel]:
            raise SystemExit(f"self-test: anchor {old!r} not in {rel}: the case would be vacuous")
        return {**files, rel: files[rel].replace(old, new, 1)}
    return mutate


def _first_pin(rel: str, ref: str):
    def mutate(files: dict[str, str]) -> dict[str, str]:
        m = re.search(rf"(uses:\s*{re.escape(ref)})@[0-9a-f]{{40}}", files[rel])
        if not m:
            raise SystemExit(f"self-test: no pinned {ref} in {rel}: the case would be vacuous")
        return {**files, rel: files[rel][: m.start()] + m.group(1) + "@stable" + files[rel][m.end():]}
    return mutate


SELF_TEST_CASES = (
    ("WH1", "a toolchain action back on @stable", _first_pin(".github/workflows/ci.yml", "dtolnay/rust-toolchain")),
    ("WH1", "the link-check action back on a tag", _first_pin(".github/workflows/link-check.yml", "lycheeverse/lychee-action")),
    ("WH2", "the author test removed from the review job",
     _sub(PR_REVIEW, f" && {ALLOWED_AUTHORS}", "")),
    ("WH3", "a secret moved back to the job-level env",
     _sub(PR_REVIEW, "    env:\n", "    env:\n      LEAK_TERMS: ${{ secrets.LEAK_TERMS }}\n")),
    ("WH3", "the checkout persists its credentials", _sub(PR_REVIEW, "persist-credentials: false", "persist-credentials: true")),
    ("WH3", "the install step keeps the identity-token request variables",
     _sub(PR_REVIEW, "unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL", "true")),
    ("WH3", "a package install in the step that holds the secrets",
     _sub(PR_REVIEW, "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}\n        run: |\n",
          "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}\n        run: |\n          python3 -m pip install anthropic\n")),
    ("WH4", "the selector without the bot-account test", _sub(PR_REVIEW, f'.user.login == \\"{BOT_LOGIN}\\" and ', "")),
    ("WH5", "the merged download folder back", _sub(RELEASE, "          path: artifacts\n", "          path: artifacts\n          merge-multiple: true\n")),
    ("WH5", "prerelease back to a literal false", _sub(RELEASE, f"prerelease: {PRERELEASE_EXPR}", "prerelease: false")),
    ("WH5", "overwrite_files left at its default", _sub(RELEASE, "          overwrite_files: false\n", "")),
    ("WH5", "fail_on_unmatched_files left at its default", _sub(RELEASE, "          fail_on_unmatched_files: true\n", "")),
    ("WH5", "an asset read from the shared folder",
     _sub(RELEASE, "artifacts/mindc-linux-x64/mindc-linux-x64.tar.gz\n", "artifacts/mindc-linux-x64.tar.gz\n")),
)


def self_test(root: Path) -> int:
    files = load(root)
    clean = failures(files)
    rc = 0
    if any(clean.values()):
        print("[FAIL] self-test: the unmutated tree is not clean, so no case below can prove a rule")
        return 1
    print("[PASS] self-test: the unmutated tree passes every rule")
    for rule, label, mutate in SELF_TEST_CASES:
        got = failures(mutate(files))
        red = [name for name, bad in got.items() if bad]
        ok = red == [rule]
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label} -> red rules {red}, want [{rule!r}]")
        rc |= 0 if ok else 1
    return rc


def main(argv: list[str]) -> int:
    if argv not in ([], ["--self-test"]):
        print("usage: check_workflow_hardening.py [--self-test]", file=sys.stderr)
        return 2
    return self_test(ROOT) if argv else check_tree(ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
