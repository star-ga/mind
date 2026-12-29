#!/usr/bin/env python3
"""The release rules that hold before a landing, not first at a tag. check_release_gating.py calls them.

  R10 form  release_candidate(): the version of Cargo.toml has no tag, so the source pins are judged in their release form.
  R13       each step of release.yml, and each condition of a workflow or a gate script on a tag, main, a ref or an
            event, has a row in scripts/release_step_copies.tsv: the copy that runs before the landing, or why there is none.
  R14       one build: release.yml builds nothing and publishes the files of the tested run, equal to its hash list. The
            texts that give a user the check of the provenance name the tag in it.
  R15       job `ready` of ci.yml judges every job, and only a push to land/next shows its check name `Ready`: a run of a
            pull request or by hand judges another base and no ANATOMY.md, so it is no proof for a landing on main.

`write-hashes DIR FILE` writes the hash list of the release files (job `hashes` of release-build.yml).
`conditions` prints the rows that R13 asks for. `self-test` plants one fault for each rule.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

from check_workflow_hardening import steps
from workflow_scan import blocks, job_display_name, release_archives, release_path, scalar_list, workflow_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "mindc_mind"))
from _selfhost_sources import start_child  # noqa: E402  the one process start of the harness

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
COPIES = "scripts/release_step_copies.tsv"
BUILD_USES = "uses: ./.github/workflows/release-build.yml"
CI = ROOT / ".github" / "workflows" / "ci.yml"
TESTED_RUN = "run-id: ${{ needs.gate.outputs.run }}"
RUN_LINE = "run: python3 scripts/run_gate.py scripts/landing_rules.py ready"
CHECK = "Ready"  # the name that the rule set of main requires
NAME_LINE = (f"name: {CHECK}${{{{ (github.event_name != 'push' || github.ref != 'refs/heads/land/next') "
             "&& ' (not a landing)' || '' }}")
NEEDS_LINE = "NEEDS: ${{ toJSON(needs) }}"
PROVENANCE_TEXTS = ("docs/install.md", ".github/actions/release-notes/action.yml")
HASHES = "--hashes hashes/release-sha256.tsv"
CONDITION_RE = re.compile(r"refs/heads/|refs/tags|github\.ref\b|github\.ref_name|github\.event_name|github\.event\.before")
MAIN_ONLY_RE = re.compile(r"^branches:(?=.*\bmain\b)(?!.*land/next)")
SCRIPT_RE = re.compile(r"\bGITHUB_REF\b|\bGITHUB_EVENT_NAME\b")


def release_candidate(root: Path) -> bool:
    """True when no tag names the version of Cargo.toml. A clone without tags reads as a candidate: the stricter form."""
    found = re.search(r'^version = "([^"]+)"', (root / "Cargo.toml").read_text(encoding="utf-8"), re.M)
    if not found:
        return True
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    ref = f"refs/tags/v{found[1]}"
    return start_child(["git", "rev-parse", "--verify", "--quiet", ref], cwd=root, capture_output=True, env=env).returncode != 0


def _code(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def release_steps(root: Path) -> list[str]:
    """`<job> / <step name>` of release.yml, in order; a step without a name is named by its first line."""
    out = []
    for job, body in workflow_jobs(root / ".github/workflows/release.yml").items():
        for step in steps(body):
            first = step.splitlines()[0].strip().removeprefix("- ")
            out.append(f"{job} / {first.removeprefix('name: ')}")
    return out


def conditions(root: Path) -> list[str]:
    """Each place where a workflow (release.yml apart) or a gate script acts by tag, main, ref or event."""
    out = []
    for path in sorted((root / ".github").rglob("*.yml")):
        if path.name == "release.yml" and path.parent.name == "workflows":
            continue
        rel = path.relative_to(root).as_posix()
        out += [f"{rel}: {ln}" for ln in _code(path.read_text(encoding="utf-8")) if CONDITION_RE.search(ln) or MAIN_ONLY_RE.search(ln)]
    out += [p.relative_to(root).as_posix() for p in sorted((root / "scripts").glob("*.*")) if p.suffix in (".py", ".sh")
            and any(SCRIPT_RE.search(ln) for ln in _code(p.read_text(encoding="utf-8")))]
    return list(dict.fromkeys(out))


def _runs_before_landing(text: str) -> bool:
    on = blocks(blocks(text, 0).get("on", ""), 2)
    return "pull_request" in on or "land/next" in on.get("push", "")


def copy_faults(root: Path, copy: str) -> str:
    """Why `workflow:job:needle` is no copy that runs before the landing, or an empty text."""
    workflow, job, needle = (copy.split(":", 2) + ["", ""])[:3]
    path = root / ".github/workflows" / workflow
    if not path.is_file() or not needle:
        return f"`{copy}` is not `<workflow>:<job>:<text of the step>`"
    body = workflow_jobs(path).get(job)
    if body is None:
        return f"{workflow} has no job `{job}`"
    if not any(needle in ln for ln in _code(body)):
        return f"job `{job}` of {workflow} does not hold `{needle}`"
    caller = root / ".github/workflows/ci.yml" if "workflow_call" in path.read_text(encoding="utf-8") else path
    if not _runs_before_landing(caller.read_text(encoding="utf-8")):
        return f"{caller.name} does not run on a pull request or a push to land/next"
    return ""


def step_copy_faults(root: Path) -> list[str]:
    rows = [ln.split("\t") for ln in (root / COPIES).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    faults = [f"{COPIES}: a row is `<step|condition>\\t<where>\\t<copy or ->\\t<reason>`: {r}" for r in rows
              if len(r) != 4 or r[0] not in ("step", "condition") or not r[3].strip()]
    if faults:
        return faults
    for kind, live in (("step", release_steps(root)), ("condition", conditions(root))):
        listed = [r[1] for r in rows if r[0] == kind]
        faults += [f"{kind} `{w}` has no row in {COPIES}: give the copy that runs before the landing, or the reason"
                   for w in live if w not in listed]
        faults += [f"{COPIES} names the {kind} `{w}`, which is not in the tree" for w in listed if w not in live]
        faults += [f"{COPIES} names the {kind} `{w}` {listed.count(w)} times" for w in dict.fromkeys(listed) if listed.count(w) > 1]
    faults += [f"{COPIES}, `{r[1]}`: {why}" for r in rows if r[2] != "-" and (why := copy_faults(root, r[2]))]
    return faults


def one_build_faults(root: Path) -> list[str]:
    flows = root / ".github/workflows"
    release, build = (flows / "release.yml").read_text(encoding="utf-8"), (flows / "release-build.yml").read_text(encoding="utf-8")
    faults = [f"release.yml builds: `{ln}`" for ln in _code(release) if re.search(r"\b(?:cargo|cross)\s+(?:build|install|rustc)\b", ln)]
    jobs = workflow_jobs(flows / "release.yml")
    loads = [(j, s) for j, body in jobs.items() for s in steps(body) if "uses: actions/download-artifact@" in s]
    if not loads:
        faults.append("release.yml downloads nothing from the tested run")
    faults += [f"a download of job `{j}` in release.yml does not take the tested run (`{TESTED_RUN}` and a `github-token`)"
               for j, s in loads if TESTED_RUN not in s or "github-token:" not in s]
    if "run: ${{ steps.verify.outputs.run }}" not in jobs.get("gate", ""):
        faults.append("the gate job of release.yml does not output the tested run")
    published = [ln for ln in _code(jobs.get("release", "")) if "check_release_gating.py --files " in ln]
    if len(published) != 2 or any(HASHES not in ln for ln in published):
        faults.append(f"job `release` must check the files before and after publishing with `{HASHES}`")
    caller = workflow_jobs(flows / "ci.yml").get("release_files", "")
    if BUILD_USES not in _code(caller) or re.search(r"^    if:", caller, re.M):
        faults.append(f"ci.yml must have a job release_files with `{BUILD_USES}` and no `if:`")
    if list(blocks(blocks(build, 0).get("on", ""), 2)) != ["workflow_call"]:
        faults.append("release-build.yml is called by ci.yml only: its one trigger is workflow_call")
    if any("actions/cache" in ln for ln in _code(build)):
        faults.append("release-build.yml restores a cache: a published file is built from a clean target")
    hashes = workflow_jobs(flows / "release-build.yml").get("hashes", "")
    if "needs: [build, macos_universal]" not in _code(hashes) or "name: release-sha256" not in _code(hashes):
        faults.append("job `hashes` of release-build.yml must follow every build and upload `release-sha256`")
    for rel in PROVENANCE_TEXTS:
        checks = [ln for ln in _code((root / rel).read_text(encoding="utf-8")) if ln.startswith("gh attestation verify ")]
        if not checks or any(" --source-ref refs/tags/v" not in ln for ln in checks):
            faults.append(f"{rel} must give `gh attestation verify` with `--source-ref refs/tags/v<version>`")
    return faults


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
    if keys.get("name", "").strip() != NAME_LINE.removeprefix("name: "):
        faults.append(f"only a push to land/next may show the check `{CHECK}`: job ready must have the line `{NAME_LINE}`")
    faults += [f"job `{j}` of {path.name} shows a check `{CHECK}` too" for path in sorted(ci.parent.glob("*.y*ml"))
               for j, body in workflow_jobs(path).items() if (path, j) != (ci, "ready") and (job_display_name(body) or j).startswith(CHECK)]
    faults += ["a step of job ready has `if` or `continue-on-error`: it could judge nothing and pass" for step in steps(jobs["ready"])
               if re.search(r"^\s+(?:- )?(?:if|continue-on-error):", step, re.M)]
    faults += [f"job `{j}` has `continue-on-error`: a red job would read as a success" for j, body in jobs.items()
               if re.search(r"^    continue-on-error:", body, re.M)]
    on = blocks(blocks(text, 0).get("on", ""), 2)
    if "land/next" not in on.get("push", "") or "pull_request" not in on:
        faults.append("ci.yml must run on a push to land/next and on a pull request")
    faults += [f"ci.yml filters `{event}` by paths: a commit with no run has no required check"
               for event in ("push", "pull_request") if re.search(r"^\s+paths(-ignore)?:", on.get(event, ""), re.M)]
    return faults


def _names(archives: list[str]) -> list[str]:
    return [name + suffix for name in archives for suffix in ("", ".sha256")]


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hash_faults(folder: Path, manifest: Path, archives: list[str]) -> list[str]:
    """Each release file is the file that the tested run built: its SHA-256 is the one of the hash list of that run."""
    if not manifest.is_file():
        return [f"the hash list {manifest} is missing"]
    rows = [ln.split() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if sorted(r[-1] for r in rows) != sorted(_names(archives)) or any(len(r) != 2 or len(r[0]) != 64 for r in rows):
        return [f"the hash list {manifest} does not hold one row for each release file"]
    faults = []
    for digest, name in rows:
        path = release_path(folder, name)
        if not path.is_file() or _digest(path) != digest:
            faults.append(f"{name} is not the file that the tested run built")
    return faults


def write_hashes(folder: Path, manifest: Path, root: Path) -> int:
    names = _names(release_archives(root))
    absent = [n for n in names if not release_path(folder, n).is_file()]
    for name in absent:
        print(f"[FAIL] {name} is missing in {folder}")
    if absent:
        return 1
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(f"{_digest(release_path(folder, n))}  {n}\n" for n in names), encoding="utf-8")
    for name in names:
        print(f"[PASS] hashed {name}")
    return 0


# --- self-test: each rule green on a control and red on a planted change ---

def _planted(tmp: Path, rel: str, old: str, new: str) -> Path:
    """A copy of the files that R13 and R14 read, with one change."""
    shutil.rmtree(tmp / "tree", ignore_errors=True)
    for folder in (".github", "scripts"):
        shutil.copytree(ROOT / folder, tmp / "tree" / folder, ignore=shutil.ignore_patterns("__pycache__", "mind-vs-rust"))
    (tmp / "tree/docs").mkdir()
    shutil.copyfile(ROOT / "docs/install.md", tmp / "tree/docs/install.md")
    path = tmp / "tree" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: {old!r} is gone, the plant plants nothing"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    return tmp / "tree"


def rule_cases(check, tmp: Path) -> None:
    check("the real release.yml has a row for each step and condition", step_copy_faults(ROOT), [])
    check("the real tree builds once", one_build_faults(ROOT), [])
    rel, ci, build, docs = (f".github/workflows/{n}.yml" for n in ("release", "ci", "release-build", "docs-claims"))
    gate_step = "      - name: Release gating contract (static)\n"
    step_plants = (
        ("a new step of release.yml", rel, gate_step, "      - name: New gate\n        run: true\n" + gate_step, "has no row"),
        ("a step that is gone", rel, "- name: Release gating contract (static)", "- name: Renamed", "is not in the tree"),
        ("a new main-only step condition", docs, "    steps:\n", "    steps:\n      - if: github.ref == 'refs/heads/main'\n        run: true\n", "has no row"),
        ("a trigger on main alone", docs, "branches: [ main, land/next ]", "branches: [ main ]", "has no row"),
        ("a copy that is gone", docs, "native_canary_gate.py --release", "native_canary_gate.py --list", "does not hold"),
        ("a script that reads the ref", "scripts/ci_parts.py", "ROOT = Path", "REF = 'GITHUB_REF'\nROOT = Path", "has no row"),
        ("a row without a reason", COPIES, "\t-\t", "\t-\t\t", "a row is"),
    )
    for name, path, old, new, want in step_plants:
        check(f"planted, {name}: red", "; ".join(step_copy_faults(_planted(tmp, path, old, new))), want)
    build_plants = (
        ("a build in release.yml", rel, gate_step, "      - run: cargo build --release --locked\n" + gate_step, "release.yml builds"),
        ("a download of this run", rel, "          run-id: ${{ needs.gate.outputs.run }}\n", "", "does not take the tested run"),
        ("no hash check of the published files", rel, "--files published --hashes hashes/release-sha256.tsv", "--files published", "before and after"),
        ("the build behind a condition", ci, "    name: Release files\n", "    name: Release files\n    if: false\n", "release_files"),
        ("no build in ci.yml", ci, BUILD_USES, "runs-on: ubuntu-24.04", "release_files"),
        ("a cache in the build", build, "    steps:\n", "    steps:\n      - uses: actions/cache@0\n", "restores a cache"),
        ("a second trigger of the build", build, "  workflow_call:\n", "  workflow_call:\n  push:\n", "workflow_call"),
        *((f"a check of the provenance with no tag in {rel}", rel, " --source-ref refs/tags/v", " #", f"{rel} must give") for rel in PROVENANCE_TEXTS),
    )
    for name, path, old, new, want in build_plants:
        check(f"planted, {name}: red", "; ".join(one_build_faults(_planted(tmp, path, old, new))), want)


def _shown_name(event: str, ref: str) -> str:
    """The check name that job `ready` of the real ci.yml has in a run; `&&` and `||` of its one expression are those of Python."""
    literal, _, rest = (job_display_name(workflow_jobs(CI)["ready"]) or "").partition("${{")
    code = rest.removesuffix("}}").replace("&&", "and").replace("||", "or")
    values = {"github.event_name": repr(event), "github.ref": repr(ref)}
    return literal + (eval(re.sub(r"github\.\w+", lambda m: values[m[0]], code.strip()), {"__builtins__": {}}) if rest else "")


def name_cases(check, _tmp: Path) -> None:
    from test_smoke_wiring_lint import freshness_enforced
    land = "refs/heads/land/next"
    for event, ref, want in (("push", land, True), ("pull_request", "refs/pull/2/merge", False), ("pull_request", land, False),
                             ("workflow_dispatch", land, False), ("workflow_dispatch", "refs/heads/x", False), ("push", "refs/heads/x", False)):
        shown = _shown_name(event, ref)
        check(f"{event} of {ref} shows {'' if want else 'not '}the required check: {shown!r}", shown == CHECK, want)
        if shown == CHECK:
            check("a run that shows it judges ANATOMY.md too", freshness_enforced({"GITHUB_EVENT_NAME": event, "GITHUB_REF": ref}), True)


def wiring_cases(check, _tmp: Path) -> None:
    text = CI.read_text(encoding="utf-8")
    check("the real ci.yml is wired", ready_wiring_faults(CI), [])
    plants = (("a job outside needs", "needs: [prior_run, ", "needs: [", "lacks ['prior_run']"),
              ("ready without always()", "    if: ${{ always() }}\n    runs-on", "    runs-on", "always()"),
              ("the script call lost", RUN_LINE, "run: echo ok", "no line"),
              ("a job that may fail", "  format:\n", "  format:\n    continue-on-error: true\n", "continue-on-error"),
              ("the check name in every run", NAME_LINE, f"name: {CHECK}", "only a push to land/next"),
              ("the check name on another job", "    name: Format Check\n", f"    name: {CHECK}\n", "job `format` of ci.yml shows"),
              ("the step of ready behind a condition", RUN_LINE, f"if: false\n        {RUN_LINE}", "a step of job ready"),
              ("no run on land/next", "branches: [ land/next ]", "branches: [ main ]", "push to land/next"),
              ("a paths filter", "  pull_request:\n", "  pull_request:\n    paths-ignore:\n      - 'docs/**'\n", "by paths"))
    for name, old, new, want in plants:
        assert old in text, old
        with tempfile.TemporaryDirectory() as tmp:
            planted = Path(tmp) / "ci.yml"
            planted.write_text(text.replace(old, new, 1), encoding="utf-8")
            check(f"planted, {name}: red", "; ".join(ready_wiring_faults(planted)), want)


def hash_cases(check, tmp: Path) -> None:
    archives = release_archives(ROOT)
    folder, manifest = tmp / "files", tmp / "hashes.tsv"
    folder.mkdir()
    for name in _names(archives):
        (folder / name).write_bytes(name.encode())
    check("the hash list of a whole folder is written", write_hashes(folder, manifest, ROOT), 0)
    check("the same files are green", hash_faults(folder, manifest, archives), [])
    for name in (archives[0], f"{archives[0]}.sha256"):
        (folder / name).write_bytes(b"another build")
        check(f"planted, another {name}: red", "; ".join(hash_faults(folder, manifest, archives)), "not the file that the tested run built")
        (folder / name).write_bytes(name.encode())
    manifest.write_text("".join(manifest.read_text(encoding="utf-8").splitlines(True)[1:]), encoding="utf-8")
    check("planted, a row lost: red", "; ".join(hash_faults(folder, manifest, archives)), "one row for each")
    check("planted, no hash list: red", "; ".join(hash_faults(folder, tmp / "none", archives)), "is missing")


def _git(repo: Path, *args: str) -> None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    start_child(["git", "-c", "user.name=t", "-c", "user.email=t@t.invalid", "-c", "commit.gpgsign=false",
                 "-c", "core.hooksPath=/dev/null", *args], cwd=repo, check=True, capture_output=True, env=env)


def release_form_cases(check, tmp: Path) -> None:
    """A source pin that is old is red before the landing: the real gate on a copy of this tree, with no GITHUB variable."""
    repo = tmp / "candidate"
    pins = "tests/fixtures/mic_record_sources_pinned.tsv"
    rows = [ln.split("\t") for ln in (ROOT / pins).read_text(encoding="utf-8").splitlines() if ln.strip() and ln[0] != "#"]
    for folder in (".github", "scripts"):
        shutil.copytree(ROOT / folder, repo / folder, ignore=shutil.ignore_patterns("__pycache__", "mind-vs-rust"))
    # The process start helper reads the compiler sources before each start, so the copy holds them.
    guard = [p.relative_to(ROOT).as_posix() for p in (ROOT / "examples/mindc_mind").rglob("*.mind")]
    for rel in ["Cargo.toml", "Cargo.lock", ".gitignore", "README.md", "docs/install.md", pins,
                "examples/mindc_mind/_selfhost_sources.py", *(r[0] for r in rows), *guard]:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, repo / rel)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "tree")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "GITHUB_"))}

    def gate() -> tuple[int, str]:
        done = start_child([sys.executable, "-B", "scripts/check_release_gating.py"], cwd=repo, capture_output=True, text=True, env=env)
        return done.returncode, done.stdout + done.stderr

    check("a version with no tag is a release candidate", release_candidate(repo), True)
    rc, out = gate()
    check(f"the gate is green on this tree as a candidate: {out[-600:] if rc else 'yes'}", rc, 0)
    table = (repo / pins).read_text(encoding="utf-8")
    (repo / pins).write_text(table.replace(rows[0][2], "0" * 40), encoding="utf-8")
    rc, out = gate()
    check("planted, an old hash in the pin table of an untagged version: red", (rc, "[R10]" in out), (1, True))
    version = re.search(r'^version = "([^"]+)"', (repo / "Cargo.toml").read_text(encoding="utf-8"), re.M)[1]
    _git(repo, "tag", f"v{version}")
    check("a tagged version is no candidate", release_candidate(repo), False)
    check("the same old hash between two releases is green", gate()[0], 0)


def self_test() -> int:
    bad = []

    def check(name: str, got, want) -> None:
        held = want in got if isinstance(want, str) and want else got == want
        print(f"[{'PASS' if held else 'FAIL'}] {name}" + ("" if held else f": got {got!r}, want {want!r}"))
        bad.extend([] if held else [name])

    with tempfile.TemporaryDirectory(prefix="release-rules-") as tmp:
        for cases in (rule_cases, name_cases, wiring_cases, hash_cases, release_form_cases):
            cases(check, Path(tmp))
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    if argv == ["self-test"]:
        return self_test()
    if argv == ["conditions"]:
        print("\n".join([f"step\t{s}" for s in release_steps(ROOT)] + [f"condition\t{c}" for c in conditions(ROOT)]))
        return 0
    if argv[:1] == ["write-hashes"] and len(argv) == 3:
        return write_hashes(Path(argv[1]), Path(argv[2]), ROOT)
    print("usage: release_rules.py {self-test|conditions|write-hashes DIR FILE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
