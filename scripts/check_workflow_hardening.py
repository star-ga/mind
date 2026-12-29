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
  WH6  A workflow gives read rights only; a write right stands in the block of the job
       that needs it. In a pull_request workflow such a job runs only on a push, or for
       the authors of WH2.
  WH7  Each `pip install` (with any option before the verb) names a file of
       .github/requirements with --require-hashes, in which each package has one version and
       the hash of its files, each package of an `npm install` has one version, each Rust
       toolchain is one version or one nightly date, and the key of a
       package source is compared with its fingerprint. A YAML form not known here is red.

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
DRAFTER = ".github/workflows/release-drafter.yml"
REQUIREMENTS = ".github/requirements/"
CRYPTO = ".github/workflows/crypto-vectors.yml"
LLVM_ACTION = ".github/actions/install-mlir-toolchain/action.yml"
RUST_NIGHTLY = ".github/actions/rust-nightly/action.yml"
ALLOWED_AUTHORS = """contains(fromJSON('["OWNER","MEMBER","COLLABORATOR"]'), github.event.pull_request.author_association)"""
PRERELEASE_EXPR = "${{ contains(needs.gate.outputs.version, '-') }}"
RELEASE_ACTION = "softprops/action-gh-release@"
BOT_LOGIN = "github-actions[bot]"
MARKER_FIXTURE = "<!-- pr-review -->"

USES_RE = re.compile(r"(?:^|[{,])\s*(?:-\s+)?['\"]?uses['\"]?\s*:\s*['\"]?([^\s'\"#]+)")
SHA_PIN_RE = re.compile(r"@[0-9a-f]{40}$")
BARE_SECRET_RE = re.compile(r"\$\{\{\s*(?:secrets\.[A-Za-z0-9_]+|github\.token)\s*\}\}")
REPO_SECRET_RE = re.compile(r"secrets\.(?!GITHUB_TOKEN\b)[A-Za-z0-9_]+")
PIP_RE = re.compile(r"\b(?:pip[0-9.]*|pipx)(?: [^;&|\n]*?)? (?:install|download|wheel|run)\b[^;&|\n]*")
NPM_RE = re.compile(r"\bnpm(?: [^;&|\n]*?)? (?:install|i|add|exec)\b([^;&|\n]*)|\bnpx\b([^;&|\n]*)")
RUST_PIN_RE = re.compile(r"^ +toolchain: (?:\d+\.\d+\.\d+|nightly-\d{4}-\d\d-\d\d)$", re.M)
MINT_RE = re.compile(r"ACTIONS_ID_TOKEN_REQUEST_URL&")
JQ_RE = re.compile(r'--jq\s+"((?:[^"\\]|\\.)*)"')


def code_lines(text: str) -> list[str]:
    """The lines that are not YAML comments."""
    return [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]


def steps(job_body: str) -> list[str]:
    """Text of each step of a job, in order, with no comment lines."""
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
    # An action or a requirement file has no jobs.
    on = blocks(text, 0).get("on", "") if re.search(r"^['\"]?jobs\b", text, re.M) else ""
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
            m = None if line.lstrip().startswith("#") else USES_RE.search(line)
            ref = m.group(1) if m else "./"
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
            installs = [i for i, s in enumerate(all_steps) if PIP_RE.search(s) or NPM_RE.search(s)]
            mints = [i for i, s in enumerate(all_steps) if MINT_RE.search(s)]
            for i in installs:
                if any(r.search(all_steps[i]) for r in (REPO_SECRET_RE, BARE_SECRET_RE)):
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


def write_rights(block: str) -> list[str]:
    """The parts of a `permissions` block that are not a `read` or `none` right; a scalar or no block is one."""
    lines = [ln.split(" #")[0].rstrip() for ln in block.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if lines == ["{}"]:
        return []
    return [ln.strip() for ln in lines if not re.fullmatch(r" +[a-z-]+: *(?:read|none)", ln)] if lines else ["no block"]


# The one job of the release that signs the build provenance, and its two write rights.
ATTEST_JOB, ATTEST_RIGHTS = "attest", ["id-token: write", "attestations: write"]


def permission_faults(text: str, publishing: list[str]) -> list[str]:
    """Each job outside *publishing* resolves to read-only rights (its own block, else that of the
    workflow), a publishing job declares `contents: write` itself, and the job of the provenance
    has the two rights of ATTEST_RIGHTS."""
    try:
        top = blocks(text, 0)
        jobs = {jid: blocks(body, 4) for jid, body in blocks(top.get("jobs", ""), 2).items()}
    except ValueError as err:
        return [str(err)]
    faults = []
    for jid, keys in jobs.items():
        own = keys.get("permissions")
        if jid in publishing:
            if not re.search(r"^ +contents: *write *(?:#.*)?$", own or "", re.M):
                faults.append(f"publishing job '{jid}' does not declare `permissions: contents: write`")
            continue
        writes = write_rights(top.get("permissions", "") if own is None else own)
        if writes and (jid, writes) != (ATTEST_JOB, ATTEST_RIGHTS):
            faults.append(f"job '{jid}' has rights that are not read-only: {', '.join(writes)}")
    if write_rights(top.get("permissions", "")):
        faults.append("the workflow-level `permissions` is not a list of read rights")
    return faults


def permission_rule_faults(text: str, publishing: list[str]) -> list[str]:
    """The faults of the rights in *text*, and its planted changes, each of which must be refused."""
    faults = permission_faults(text, publishing)
    if faults:
        return faults
    job, top = "    permissions:\n      contents: read\n", "\npermissions:\n  contents: read\n"
    sign = job + "      id-token: write"
    planted = {"a job with `contents: write`": (job, job.replace("read", "write")),
               "a job with `write-all`": (job, "    permissions: write-all\n"),
               "a job with `id-token: write`": (job, job + "      id-token: write\n"),
               "a job with a quoted key": (job, '    "permissions": write-all\n'),
               "a job with a blank before a colon": (job, "    permissions : write-all\n"),
               "a job with an explicit key": (job, "    ? permissions\n    : write-all\n"),
               "a new job with a quoted name": ("\njobs:\n", '\njobs:\n  "extra":\n    permissions: write-all\n'),
               "a new job on one line": ("\njobs:\n", "\njobs:\n  extra: {permissions: write-all}\n"),
               "a workflow with a quoted key": (top, '\n"permissions": write-all\n'),
               "the provenance job with `contents: write`": (sign, sign.replace("read", "write")),
               "another job with the rights of the provenance": ("\n  attest:\n", "\n  signs:\n"),
               "a workflow with `write-all`": (top, "\npermissions: write-all\n"),
               "a workflow with no block": (top, "\n")}
    return [f"the planted change `{name}` is not refused" for name, (old, new) in planted.items()
            if old not in text or not permission_faults(text.replace(old, new, 1), publishing)]


# The second read of the tag: the last line of the step directly before the publication.
RECHECK_RUN = 'run: python3 scripts/verify_ci_green.py --repo "$GITHUB_REPOSITORY" --ref "$GITHUB_REF" --tag-only'


# The line of release-build.yml that compares the list of a Rust version with its digest.
LIST_CHECK = 'test "${got%% *}" = "$LIST_SHA256" ||'


def _rust_list_faults(text: str) -> list[str]:
    """Each Rust version that the build installs has the SHA-256 of its list in a step before the first use of Rust."""
    versions = set(re.findall(r"--default-toolchain (\S+)", text))
    before = re.split(r"\n {6}- ", re.split(r"rust-stable\n|--default-toolchain ", text)[0])
    step = next((s for s in before if LIST_CHECK in s), "")
    named = set(re.findall(r"^ +RUST: (\S+)\n +LIST_SHA256: [0-9a-f]{64}$", step, re.M))
    held = named == versions and not re.search(r"^ +(?:if|continue-on-error):", step, re.M)
    return [] if held else [f"the list of Rust {sorted(versions)} is not compared with a digest of the build file before its use"]


def _publication_faults(text: str, publishing: list[str]) -> list[str]:
    text = "\n".join(ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    steps_of = {jid: re.split(r"\n {6}- ", body) for jid, body in blocks(blocks(text, 0).get("jobs", ""), 2).items()}
    out = [f"a checkout of job '{jid}' keeps its token" for jid, own in steps_of.items() for s in own
           if "actions/checkout@" in s and not re.search(r"^ +persist-credentials: false$", s, re.M)]
    for jid in publishing:
        before = next((steps_of[jid][i - 1] for i, s in enumerate(steps_of[jid]) if "action-gh-release@" in s), "")
        lines = [ln.strip() for ln in before.splitlines()]
        if lines[-1:] != [RECHECK_RUN] or any(ln.startswith(("if:", "continue-on-error:")) for ln in lines):
            out.append(f"job '{jid}' does not read the tag again in the step before it publishes")
    out += ["rustup-init is checked against a hash from its own server"] * ("rustup-init.sha256" in text)
    return out + _rust_list_faults(text) + [f"Rust {v} is no exact version" for v in re.findall(r"--default-toolchain (\S+)", text)
                  if not re.fullmatch(r"\d+\.\d+\.\d+", v)]


def publication_faults(text: str, build: str, publishing: list[str]) -> list[str]:
    """The faults of the publication in *text* and of the *build* of its files, and the planted
    changes of both, each of which must be refused."""
    kept = ("persist-credentials: false", "persist-credentials: true")
    planted = {"the second read removed": (text, RECHECK_RUN, "run: true"), "its result unused": (text, RECHECK_RUN, RECHECK_RUN + " || true"),
               "a kept token": (text, *kept), "a kept token in the build": (build, *kept),
               "a Rust channel": (build, "--default-toolchain 1.", "--default-toolchain stable #1."),
               "the list of Rust not compared": (build, LIST_CHECK, "true ||"), "the list of another Rust": (build, " RUST: 1.", " RUST: 0."),
               "the digest of the list lost": (build, "LIST_SHA256: ", "LIST_SHA256: x"),
               "the list step behind a condition": (build, "        env:\n          RUST: ", "        if: false\n        env:\n          RUST: ")}
    found = _publication_faults(text, publishing) + _publication_faults(build, [])
    return found or [f"the planted change `{name}` is not refused" for name, (whole, old, new) in planted.items()
                     if old not in whole or not _publication_faults(whole.replace(old, new, 1), publishing if whole is text else [])]


def wh6_rights(files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in sorted(files.items()):
        if not rel.startswith(".github/workflows/"):
            continue
        top = blocks(text, 0)
        for right in write_rights(top.get("permissions", "")):
            bad.append(f"WH6 {rel}: the workflow-level permissions hold {right!r}, want read rights only")
        for job, body in blocks(top.get("jobs", ""), 2).items():
            keys = blocks(body, 4)
            writes = write_rights(keys["permissions"]) if "permissions" in keys else []
            cond = keys.get("if", "").strip()
            guarded = ALLOWED_AUTHORS in cond or cond == "github.event_name == 'push'"
            if writes and is_pull_request_workflow(text) and not guarded:
                bad.append(f"WH6 {rel} job {job}: {', '.join(writes)} on a pull request with no guard")
    return bad


def loose_packages(text: str) -> list[str]:
    """The rows of a requirement file that are not one version with the hash of a file."""
    rows = [r for r in text.replace("\\\n", " ").splitlines() if r.strip() and not r.startswith("#")]
    return [r.split()[0] for r in rows if not re.fullmatch(r"[a-z0-9-]+==[0-9][0-9.]*(?: +--hash=sha256:[0-9a-f]{64})+ *", r)] or ([] if rows else ["(empty)"])


def wh7_packages(files: dict[str, str]) -> list[str]:
    bad = []
    for rel, text in sorted(files.items()):
        if rel.startswith(REQUIREMENTS):
            bad += [f"WH7 {rel}: {name} has no version with a hash" for name in loose_packages(text)]
            continue
        code = "\n".join(code_lines(re.sub(r" *\\\n *", " ", text)))
        for call in PIP_RE.findall(code):
            m = re.search(r"--require-hashes -r \"?(?:\$GITHUB_WORKSPACE/)?(\S+\.txt)", call)
            if not m or m.group(1) not in files:
                bad.append(f"WH7 {rel}: `{call.strip()}` takes a package with no hash")
        for m in NPM_RE.finditer(code):
            names = [w for w in (m.group(1) or m.group(2) or "").split() if not w.startswith("-")]
            if not names or any(not re.search(r".@\d+\.\d+\.\d+$", w) for w in names):
                bad.append(f"WH7 {rel}: `{m.group(0).strip()}` names no version")
        for step in code.split("dtolnay/rust-toolchain@")[1:]:
            if not RUST_PIN_RE.search(re.split(r"\n *- ", step)[0]):
                bad.append(f"WH7 {rel}: a Rust toolchain with no exact version")
        if len(re.findall(r"\.gpg\.key\b", text)) != len(re.findall(r"!= [0-9A-F]{40} \]", text)):
            bad.append(f"WH7 {rel}: a downloaded signing key is not compared with its fingerprint")
    return bad


RULES = (("WH1", wh1_pins), ("WH2", wh2_guard), ("WH3", wh3_secret_scope), ("WH4", wh4_selector), ("WH5", wh5_release),
         ("WH6", wh6_rights), ("WH7", wh7_packages))


def load(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted((root / ".github").rglob("*")):
        if path.is_file() and (path.suffix in (".yml", ".yaml") or path.parent.name == "requirements"):
            files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return files


def failures(files: dict[str, str]) -> dict[str, list[str]]:
    def run(name: str, rule) -> list[str]:
        try:
            return rule(files)
        except ValueError as err:
            return [f"{name}: {err}"]
    return {name: run(name, rule) for name, rule in RULES}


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
    ("WH1", "a toolchain action back on @stable", _first_pin(RUST_NIGHTLY, "dtolnay/rust-toolchain")),
    ("WH1", "the link-check action back on a tag", _first_pin(".github/workflows/link-check.yml", "lycheeverse/lychee-action")),
    ("WH2 WH6", "the author test removed from the review job",
     _sub(PR_REVIEW, f" && {ALLOWED_AUTHORS}", "")),
    ("WH3", "a secret moved back to the job-level env",
     _sub(PR_REVIEW, "    env:\n", "    env:\n      LEAK_TERMS: ${{ secrets.LEAK_TERMS }}\n")),
    ("WH3", "the checkout persists its credentials", _sub(PR_REVIEW, "persist-credentials: false", "persist-credentials: true")),
    ("WH3", "the install step keeps the identity-token request variables",
     _sub(PR_REVIEW, "unset ACTIONS_ID_TOKEN_REQUEST_TOKEN ACTIONS_ID_TOKEN_REQUEST_URL", "true")),
    ("WH3 WH7", "a package install in the step that holds the secrets",
     _sub(PR_REVIEW, "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}\n        run: |\n",
          "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}\n        run: |\n          python3 -m pip install anthropic\n")),
    ("WH4", "the selector without the bot-account test", _sub(PR_REVIEW, f'.user.login == \\"{BOT_LOGIN}\\" and ', "")),
    ("WH5", "the merged download folder back", _sub(RELEASE, "          path: artifacts\n", "          path: artifacts\n          merge-multiple: true\n")),
    ("WH5", "prerelease back to a literal false", _sub(RELEASE, f"prerelease: {PRERELEASE_EXPR}", "prerelease: false")),
    ("WH5", "overwrite_files left at its default", _sub(RELEASE, "          overwrite_files: false\n", "")),
    ("WH5", "fail_on_unmatched_files left at its default", _sub(RELEASE, "          fail_on_unmatched_files: true\n", "")),
    ("WH5", "an asset read from the shared folder",
     _sub(RELEASE, "artifacts/mindc-linux-x64/mindc-linux-x64.tar.gz\n", "artifacts/mindc-linux-x64.tar.gz\n")),
    ("WH6", "the draft job runs on a pull request with its write right",
     _sub(DRAFTER, "    if: github.event_name == 'push'\n", "")),
    ("WH6", "a workflow that gives each job a write right", _sub(DRAFTER, "permissions:\n  contents: read\n", "permissions:\n  contents: write\n")),
    ("WH7", "a package by its name alone", _sub(CRYPTO, "--require-hashes -r .github/requirements/crypto-vectors.txt", "cryptography")),
    ("WH7", "a package behind an option of pip", _sub(CRYPTO, "pip install --require-hashes -r", "pip --quiet install cryptography -r")),
    ("WH7", "a package on a continued line", _sub(CRYPTO, "pip install --require-hashes -r", "pip \\\n            install cryptography -r")),
    ("WH7", "a Rust channel with no version", _sub(RUST_NIGHTLY, "toolchain: nightly-", "toolchain: nightly #")),
    ("WH1", "an action by a quoted key", _sub(CRYPTO, "uses: actions/checkout@", '"uses" : actions/checkout@v7 #')),
    ("WH6", "a quoted rights key", _sub(DRAFTER, "    permissions:\n", '    "permissions":\n')),
    ("WH7", "a requirement with no hash", _sub(REQUIREMENTS + "numeric-oracles.txt", "numpy==", "scipy==1.0.0\nnumpy==")),
    ("WH7", "an npm client with no version", _sub(PR_REVIEW, "@anthropic-ai/claude-code@2.1.311", "@anthropic-ai/claude-code")),
    ("WH7", "a signing key that nothing compares", _sub(LLVM_ACTION, "!= 6084F3CF814B57C1CF12EFD515CF4D18AF4F7421 ]", "= x ]")),
    ("WH6", "a workflow with no rights block", _sub(DRAFTER, "permissions:\n  contents: read\n\n", "")),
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
        want = rule.split()
        ok = red == want
        print(f"[{'PASS' if ok else 'FAIL'}] self-test: {label} -> red rules {red}, want {want}")
        rc |= 0 if ok else 1
    return rc


def main(argv: list[str]) -> int:
    if argv not in ([], ["--self-test"]):
        print("usage: check_workflow_hardening.py [--self-test]", file=sys.stderr)
        return 2
    return self_test(ROOT) if argv else check_tree(ROOT)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
