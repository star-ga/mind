#!/usr/bin/env python3
"""workflow_scan.py — dependency-free structural reader for the GitHub Actions
workflow YAML in this repo.

The lints that use it run with the `actions/setup-python` interpreter of docs-claims.yml
(no third-party package) and with the `python3` of a maintainer. A gate must not pass because
an import was missing, so this module reads, with the stdlib only, the subset of YAML that our
workflows use: block mappings with 2-space indentation, block sequences, inline flow sequences
and block scalars (kept as opaque text). It is not a YAML parser: it answers which jobs exist,
what a job declares and which raw text stands inside it, and it refuses another form.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import re
import shlex
import fnmatch
import json
import subprocess
import sys
import tempfile
from pathlib import Path

_KEY_RE = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z0-9_.\-]+):(?P<rest>.*)$")


def _significant(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#")


def blocks(text: str, indent: int) -> dict[str, str]:
    """Map every `key:` at exactly `indent` spaces to the raw text beneath it, in source order.

    The value starts with what stands behind the colon, so `needs: build` and a list below
    `needs:` both hold "build". YAML has more spellings of a mapping (a key in quotes, a blank
    before the colon, `? key`, `{key: x}`, another indentation). This reader does not know them,
    so it refuses them (ValueError).
    """
    if re.search("[\x0b\x0c\x1c-\x1e\x85\u2028\u2029]", text):
        raise ValueError("a line end that YAML does not know")
    lines = text.splitlines()
    starts: list[tuple[int, str, str]] = []
    for i, line in enumerate(lines):
        if not _significant(line) or line.startswith(" " * (indent + 1)) and starts:
            continue
        m = _KEY_RE.match(line)
        if m and len(m.group("indent")) == indent and m.group("key") not in {k for _, k, _ in starts}:
            starts.append((i, m.group("key"), m.group("rest").strip()))
        elif not (starts and re.match(rf" {{{indent}}}- ", line)):
            raise ValueError(f"line {line.strip()!r} is not one new `key:` at {indent} blanks")

    out: dict[str, str] = {}
    for n, (i, key, rest) in enumerate(starts):
        end = len(lines)
        for j in range(i + 1, len(lines)):
            line = lines[j]
            if not _significant(line):
                continue
            leading = len(line) - len(line.lstrip(" "))
            if leading <= indent:
                end = j
                break
        body = "\n".join(lines[i + 1 : end])
        out[key] = (rest + "\n" + body) if rest else body
    return out


def scalar_list(body: str) -> list[str]:
    """Read a `needs:`-shaped value: scalar, `[a, b]` flow list, or `- a` block."""
    body = body.strip()
    if not body:
        return []
    if body.startswith("["):
        inner = body[1 : body.index("]")] if "]" in body else body[1:]
        return [p.strip().strip("'\"") for p in inner.split(",") if p.strip()]
    items = [
        ln.strip()[1:].strip().strip("'\"")
        for ln in body.splitlines()
        if ln.strip().startswith("- ")
    ]
    if items:
        return items
    first = body.splitlines()[0].strip().strip("'\"")
    return [first] if first else []


def workflow_jobs(path: Path) -> dict[str, str]:
    """job id -> raw body text, for one workflow file."""
    text = path.read_text(encoding="utf-8")
    top = blocks(text, 0)
    if "jobs" not in top:
        return {}
    return blocks(top["jobs"], 2)


def job_display_name(job_body: str) -> str | None:
    """The literal `name:` a job declares, or None when it relies on the id."""
    fields = blocks(job_body, 4)
    name = fields.get("name")
    if name is None:
        return None
    return name.splitlines()[0].strip().strip("'\"")


def name_prefix(display_name: str) -> str:
    """The stable prefix of a job's check-run name.

    GitHub renders a matrix job as `<name> (<matrix values>)`, and a `name:`
    that interpolates `${{ matrix.* }}` renders with those values substituted.
    Neither expansion is knowable from the file, so the checked contract is the
    part before the first interpolation — everything to its left is literal and
    stable across matrix edits.
    """
    cut = display_name.find("${{")
    return display_name if cut < 0 else display_name[:cut]


_RUN_BLOCK_RE = re.compile(r"^(?P<indent> +)run:\s*[|>][0-9+\-]*\s*$")
_ASSIGNED_COMMAND_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\$\((?P<body>.*)\)$")
_CARGO_TEST_RE = re.compile(
    r"^(?:timeout\s+(?P<timeout>[1-9][0-9]*)\s+)?cargo\s+test(?:\s+(?P<args>.*))?$"
)


def _shell_run_blocks(job_body: str) -> list[str]:
    """Return dedented shell bodies from YAML ``run: |``/``run: >`` fields."""
    lines = job_body.splitlines()
    scripts: list[str] = []
    i = 0
    while i < len(lines):
        match = _RUN_BLOCK_RE.match(lines[i])
        if match is None:
            i += 1
            continue
        header_indent = len(match.group("indent"))
        start = i + 1
        end = start
        while end < len(lines):
            line = lines[end]
            if line.strip() and len(line) - len(line.lstrip(" ")) <= header_indent:
                break
            end += 1
        body = lines[start:end]
        indents = [len(line) - len(line.lstrip(" ")) for line in body if line.strip()]
        if indents:
            block_indent = min(indents)
            scripts.append("\n".join(line[block_indent:] if line.strip() else "" for line in body))
        i = end
    return scripts


def _logical_shell_lines(script: str) -> list[str]:
    """Join only shell backslash-newline continuations, preserving other spaces."""
    lines = script.splitlines()
    logical: list[str] = []
    pending = ""
    for line in lines:
        pending += line
        if pending.endswith("\\"):
            pending = pending[:-1]
            continue
        logical.append(pending)
        pending = ""
    if pending:
        raise ValueError("cargo-test command ends with an unterminated continuation")
    return logical


def _cargo_test_command(line: str) -> tuple[str, str] | None:
    """Parse one supported simple shell command, or reject ambiguous execution."""
    command = line.strip()
    if not command or command.startswith("#"):
        return None
    assigned = _ASSIGNED_COMMAND_RE.fullmatch(command)
    if assigned is not None:
        command = assigned.group("body").strip()
    match = _CARGO_TEST_RE.fullmatch(command)
    if match is not None:
        return match.group("args") or "", match.group("timeout") or ""
    if "cargo test" not in command:
        return None
    # Quoted labels and diagnostics are data, not executable commands.
    try:
        words = shlex.split(command, comments=True, posix=True)
    except ValueError as exc:
        raise ValueError(f"unparseable shell line mentioning cargo test: {line!r}: {exc}") from exc
    if words and words[0] in {"echo", "printf"} and "$(" not in command and "`" not in command:
        return None
    if (len(words) == 1 and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])
            and "$(" not in command and "`" not in command):
        return None
    raise ValueError(f"unsupported shell wrapper around cargo test: {line!r}")


def _without_cargo_option(argv: list[str], option: str) -> list[str]:
    """Remove a Cargo option before ``--`` while preserving libtest arguments."""
    separator = argv.index("--") if "--" in argv else len(argv)
    return [word for n, word in enumerate(argv) if n >= separator or word != option]


def _features_and_selectors(argv: list[str]) -> tuple[str, list[str]]:
    """Summarise feature and selector args without changing the executable argv."""
    separator = argv.index("--") if "--" in argv else len(argv)
    cargo_argv = argv[:separator]
    features = ""
    selectors: list[str] = []
    options_with_values = {
        "--bench", "--bin", "--example", "--exclude", "--features", "--jobs",
        "--manifest-path", "--package", "--target", "--target-dir", "--test", "-j", "-p",
    }
    selector_options = {"--bench", "--bin", "--example", "--test"}
    n = 0
    while n < len(cargo_argv):
        word = cargo_argv[n]
        if word == "--lib":
            selectors.append(word)
        elif word.startswith("--features="):
            features = word.split("=", 1)[1]
        elif any(word.startswith(prefix + "=") for prefix in selector_options):
            selectors.append(word)
        elif word in options_with_values:
            if n + 1 >= len(cargo_argv):
                raise ValueError(f"cargo test option {word!r} has no value")
            value = cargo_argv[n + 1]
            if word == "--features":
                features = value
            if word in selector_options:
                selectors.extend((word, value))
            n += 1
        elif not word.startswith("-"):
            selectors.append(word)
        n += 1
    if separator < len(argv):
        selectors.extend(argv[separator:])
    return features, selectors


def cargo_test_matrix(job_body: str) -> list[dict[str, object]]:
    """Extract every cargo-test invocation from one job body.

    The result keeps the invocation text and its feature expression.  This is
    deliberately scoped to a job body: other workflow jobs may run different
    tests and must not silently expand the preflight contract.
    """
    scripts = _shell_run_blocks(job_body) or [job_body]
    rows: list[dict[str, object]] = []
    for line in (line for script in scripts for line in _logical_shell_lines(script)):
        parsed = _cargo_test_command(line)
        if parsed is None:
            continue
        args, timeout = parsed
        try:
            words = shlex.split(args, comments=True, posix=True)
        except ValueError as exc:
            raise ValueError(f"unparseable cargo test argv: {line!r}: {exc}") from exc
        features, selector = _features_and_selectors(words)
        locked = "--locked" in words[:words.index("--") if "--" in words else len(words)]
        executable_argv = _without_cargo_option(words, "--locked")
        rows.append({"command": line.strip(), "features": features,
                     "selector": " ".join(selector), "selector_argv": selector,
                     "argv": executable_argv, "timeout": timeout,
                     "lock_modes": ["locked" if locked else "unlocked"]})
    # Collapse only the locked/unlocked forms of the exact same Cargo argv.
    # Release mode, default-feature state, filters, selectors, and future flags
    # are all part of the key and therefore remain distinct CI invocations.
    unique: dict[tuple[str, ...], dict[str, object]] = {}
    for row in rows:
        key = tuple(row["argv"])
        prior = unique.get(key)
        if prior is None:
            unique[key] = row
            continue
        prior["lock_modes"] = sorted(set(prior["lock_modes"]) | set(row["lock_modes"]))
        if int(row.get("timeout") or 0) > int(prior.get("timeout") or 0):
            prior["timeout"] = row["timeout"]
            prior["command"] = row["command"]
    return list(unique.values())


def cargo_test_execution_argv(row: dict[str, object], locked: bool) -> list[str]:
    """Build the exact Cargo argv, inserting local policy before libtest's ``--``."""
    raw = row.get("argv")
    if not isinstance(raw, list) or not raw or not all(isinstance(word, str) for word in raw):
        raise ValueError("cargo test row has no valid parsed argv")
    argv = _without_cargo_option(list(raw), "--locked")
    separator = argv.index("--") if "--" in argv else len(argv)
    cargo_options = argv[:separator]
    inserted: list[str] = []
    if "--no-fail-fast" not in cargo_options:
        inserted.append("--no-fail-fast")
    if locked and "--locked" not in cargo_options:
        inserted.append("--locked")
    return argv[:separator] + inserted + argv[separator:]


_TEST_RESULT_RE = re.compile(
    r"^test result: (?:ok|FAILED)\. ([0-9]+) passed; ([0-9]+) failed;"
)

# The row (like CI build_test, which sets neither) decides these two variables;
# the caller's shell does not. A leaked MIND_BENCH_REQUIRE=1 reds the rows that
# build without mlir-build on purpose.
TIER_OWNED_ENV = ("MIND_BENCH_REQUIRE", "MIND_INTDOT_VNNI_VERIFY")
# Neither CI build_test nor the workflow env sets a MIND* variable (`_self_test`
# reads YAML env keys, shell assignments, `export` and $GITHUB_ENV lines), so no
# caller value of one reaches a row either. A caller's MINDC_BIN (a std-surface
# release mindc) pointed the trace-hash test of the bare row at that binary,
# which emits the keystone the row must refuse.
ROW_UNSET_PREFIX = "MIND"
# A MIND* name that a job body or an env block gives its steps: a YAML key, or a
# shell assignment (`X=`, `export X=`, an `X=...` line echoed into $GITHUB_ENV).
_MIND_ENV_KEY_RE = re.compile(r"^\s*(MIND\w*)\s*:", re.M)
_MIND_ASSIGN_RE = re.compile(r"(?<![\w$])(MIND\w*)=")


def _row_probe_env() -> tuple[str, ...]:
    """What the row probe exports: the tier-owned pair, every toolchain handle
    the vacuity sweep sets, and one name that no list holds, so only the prefix
    rule drops all of them.

    The handle names are READ from the runner, never typed here: this file runs
    no compiler, and a typed handle name makes the sweep read it as a gate that
    consults one.
    """
    import run_gate  # lazy: only the self-test needs the runner
    return (*TIER_OWNED_ENV, *run_gate.ENV_POINTED_HANDLES,
            "MIND_HYGIENE_BASE", "MIND_ROW_PROBE_UNLISTED")


def mind_env_names(text: str) -> list[str]:
    """Every MIND* name that `text` sets for the steps it governs (comments skipped)."""
    body = "\n".join(line for line in text.splitlines() if _significant(line))
    return sorted(set(_MIND_ENV_KEY_RE.findall(body)) | set(_MIND_ASSIGN_RE.findall(body)))


def run_cargo_test_matrix(root: Path) -> int:
    """Execute the derived matrix without a shell or an argv serialization layer."""
    jobs = workflow_jobs(root / ".github/workflows/ci.yml")
    rows = cargo_test_matrix(jobs.get("build_test", ""))
    if len(rows) < 10:
        raise ValueError(f"build_test cargo matrix has {len(rows)} semantic rows; need >=10")
    locked = (root / "Cargo.lock").is_file()
    row_env = {k: v for k, v in os.environ.items()
               if k not in TIER_OWNED_ENV and not k.startswith(ROW_UNSET_PREFIX)}
    failures = 0
    for index, row in enumerate(rows, 1):
        argv = cargo_test_execution_argv(row, locked)
        timeout_value = row.get("timeout")
        if not isinstance(timeout_value, str) or (timeout_value and not timeout_value.isdigit()):
            raise ValueError(f"cargo test row {index} has invalid timeout {timeout_value!r}")
        timeout = int(timeout_value) if timeout_value else None
        command = ["cargo", "test", *argv]
        label = row.get("features") or "<none>"
        try:
            result = subprocess.run(
                command, cwd=root, capture_output=True, text=True, timeout=timeout,
                check=False, env=row_env,
            )
        except subprocess.TimeoutExpired as exc:
            print(f"FAIL feature row {label!r} timed out after {timeout}s; argv={json.dumps(argv)}")
            if exc.stdout:
                print(str(exc.stdout)[-2000:])
            failures += 1
            continue
        except OSError as exc:
            print(f"FAIL feature row {label!r} could not execute cargo: {exc}")
            failures += 1
            continue
        output = result.stdout + result.stderr
        counts = [_TEST_RESULT_RE.match(line) for line in output.splitlines()]
        matched = [match for match in counts if match is not None]
        passed = sum(int(match.group(1)) for match in matched)
        failed = sum(int(match.group(2)) for match in matched)
        if result.returncode != 0 or failed != 0 or passed < 1:
            print(
                f"FAIL feature row {label!r} (passed={passed} failed={failed} "
                f"rc={result.returncode}); argv={json.dumps(argv)}"
            )
            for output_line in output.splitlines()[-15:]:
                print(output_line)
            failures += 1
        else:
            print(
                f"ok feature row {label!r} (passed={passed} failed={failed} "
                f"rc={result.returncode}); argv={json.dumps(argv)}"
            )
    print(f"cargo test matrix: rows={len(rows)} failed_rows={failures}")
    return 1 if failures else 0


# The release stop of the native canary references: the whole step is its name and this line.
APPROVAL_RUN = "run: python3 scripts/run_gate.py --min-asserted 1 examples/mindc_mind/native_canary_gate.py --release"


def _approval_held(body: str) -> bool:
    """The gate job runs the release stop unconditionally: one step, nothing on it but its name and the exact run line."""
    text = "\n".join(ln for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("#"))
    steps = [[ln.strip() for ln in s.splitlines()] for s in re.split(r"\n      - ", text) if "native_canary_gate.py" in s]
    return (len(steps) == 1 and steps[0][0].startswith("name:") and steps[0][1:] == [APPROVAL_RUN]
            and not {"if", "continue-on-error"} & set(blocks(body, 4)))


def approval_stop_faults(body: str) -> list[str]:
    """The faults of the release stop in the gate job, and its five planted changes, each of which must be refused."""
    if not _approval_held(body):
        return [f"the gate job does not hold the step `{APPROVAL_RUN}` with no `if`, `continue-on-error` or `||`"]
    step = "        " + APPROVAL_RUN
    planted = {"the step removed": "", "if: false": f"        if: false\n{step}",
               "continue-on-error: true": f"        continue-on-error: true\n{step}",
               "|| true": f"{step} || true", "another flag": step.replace("--release", "--list")}
    return [f"the planted change `{name}` is not refused" for name, new in planted.items()
            if _approval_held(body.replace(step, new))]


def _ok(check: str) -> None:
    """One verdict line per check that held; run_gate counts these lines."""
    print(f"PASS  workflow_scan self-test: {check}")


def _self_test() -> int:
    """Exercise the build-test cargo matrix contract without third-party YAML."""
    root = Path(__file__).resolve().parents[1]
    text = (root / ".github/workflows/ci.yml").read_text()
    top = blocks(text, 0)
    jobs = blocks(top["jobs"], 2)
    rows = cargo_test_matrix(jobs["build_test"])
    if len(rows) < 10:
        raise AssertionError(f"build_test cargo matrix has {len(rows)} invocations; need >=10")
    features = {row["features"] for row in rows}
    required = {"", "std-surface", "std-surface,cross-module-imports", "autodiff",
                "mlir-lowering", "cpu-buffers", "ffi-c"}
    missing = sorted(required - features)
    if missing:
        raise AssertionError(f"build_test cargo matrix missing feature rows: {missing}")
    _ok(f"build_test has {len(rows)} rows and every required feature set")
    # The rows run with no caller MIND* variable because CI sets none for them.
    ci_mind_env = mind_env_names(jobs["build_test"]) + mind_env_names(top.get("env", ""))
    if ci_mind_env:
        raise AssertionError(f"build_test or the workflow env sets {ci_mind_env}; the matrix rows drop every MIND* variable")
    _ok("neither build_test nor the workflow env sets a MIND* variable")
    # Cargo.lock is committed, so every CI row must resolve against it.
    unlocked = [row["command"] for row in rows if row["lock_modes"] != ["locked"]]
    if unlocked:
        raise AssertionError(f"build_test runs cargo test without --locked: {unlocked}")
    _ok("every build_test row is --locked")
    pair = cargo_test_matrix("cargo test --features x\ncargo test --locked --features x")
    if len(pair) != 1 or set(pair[0]["lock_modes"]) != {"locked", "unlocked"}:
        raise AssertionError(f"lock/no-lock forms of one argv were not normalized together: {pair}")
    _ok("lock and no-lock forms of one argv are one row")
    # Adversarial parser contract: continuations and quoted arguments must
    # remain one invocation, while the lock/no-lock duplicate collapses only
    # after preserving its selector and strongest timeout.
    probe = "\n".join([
        "timeout 60 cargo test --verbose \\",
        '  --features "std-surface cross-module-imports" --test "fixture suite" -- "case one"',
        "timeout 90 cargo test --verbose --features 'std-surface cross-module-imports' --test 'fixture suite' -- 'case one'",
    ])
    probe_rows = cargo_test_matrix(probe)
    if len(probe_rows) != 1 or probe_rows[0]["features"] != "std-surface cross-module-imports":
        raise AssertionError(f"quoted/continued cargo command was not normalized: {probe_rows}")
    expected_argv = ["--verbose", "--features", "std-surface cross-module-imports",
                     "--test", "fixture suite", "--", "case one"]
    if probe_rows[0]["selector_argv"] != ["--test", "fixture suite", "--", "case one"]:
        raise AssertionError(f"selector was not preserved: {probe_rows}")
    if probe_rows[0]["argv"] != expected_argv or probe_rows[0]["timeout"] != "90":
        raise AssertionError(f"argv/timeout was not preserved: {probe_rows}")
    _ok("continued and quoted commands keep argv, selector and timeout")

    # Extraction is executable-shell scoped.  Prose and echo labels are not
    # commands, shell wrapper punctuation is not an argument, quoted whitespace
    # is data, and otherwise-distinct Cargo invocations must not be collapsed
    # merely because their feature and selector summaries happen to match.
    adversarial = "\n".join([
        'echo "cargo test --features fake"',
        'label="cargo test --features also-fake"',
        'out=$(timeout 7 cargo test --release --features real --lib "case  (one)")',
        'cargo test --features real --lib "case  (one)"',
    ])
    adversarial_rows = cargo_test_matrix(adversarial)
    if len(adversarial_rows) != 2:
        raise AssertionError(f"fake command accepted or distinct argv collapsed: {adversarial_rows}")
    if adversarial_rows[0]["argv"][-1] != "case  (one)":
        raise AssertionError(f"quoted argv or wrapper suffix was corrupted: {adversarial_rows}")
    if adversarial_rows[0]["timeout"] != "7" or "--release" not in adversarial_rows[0]["argv"]:
        raise AssertionError(f"timeout/release argv was not preserved: {adversarial_rows}")
    _ok("echo labels are not commands; distinct argv stay distinct")
    try:
        cargo_test_matrix('echo "$(cargo test --features hidden)"')
    except ValueError:
        pass
    else:
        raise AssertionError("executable cargo command substitution was mistaken for an echo label")
    _ok("a cargo command substitution is refused")
    boundary = {"argv": ["--features", "real", "--", "--locked", "--no-fail-fast"]}
    expected = ["--features", "real", "--no-fail-fast", "--locked", "--", "--locked", "--no-fail-fast"]
    if cargo_test_execution_argv(boundary, True) != expected:
        raise AssertionError("Cargo options were not inserted before the libtest separator")
    _ok("cargo options go before the libtest separator")
    _matrix_row_environment_probe(root)
    _ok("matrix rows inherit no caller MIND* variable")
    return 0


def _matrix_row_environment_probe(root: Path) -> None:
    """Run the real matrix runner against a fake cargo that records what it inherits.

    Every name of _row_probe_env() is exported to the parent first. A control call
    proves the fake cargo can see them; every matrix row must then see no MIND*
    variable at all.
    """
    probe_env = _row_probe_env()
    with tempfile.TemporaryDirectory() as td:
        record = Path(td) / "env.log"
        fake = Path(td) / "cargo"
        fake.write_text(
            "#!/bin/sh\n"
            "env | sed -n 's/^\\(MIND[A-Za-z0-9_]*\\)=.*/\\1/p' | sort | tr '\\n' ' '"
            ' >> "$WORKFLOW_SCAN_PROBE_RECORD"\n'
            'echo >> "$WORKFLOW_SCAN_PROBE_RECORD"\n'
            'echo "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out"\n',
            encoding="utf-8",
        )
        fake.chmod(0o755)
        saved = dict(os.environ)
        os.environ.update({
            "PATH": f"{td}{os.pathsep}{saved.get('PATH', '')}",
            "WORKFLOW_SCAN_PROBE_RECORD": str(record),
            **{name: "1" for name in probe_env},
        })
        try:
            subprocess.run([str(fake)], check=True, capture_output=True)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = run_cargo_test_matrix(root)
        finally:
            os.environ.clear()
            os.environ.update(saved)
        seen = record.read_text(encoding="utf-8").splitlines()
    control = set(seen[0].split()) if seen else set()
    unseen = sorted(set(probe_env) - control)
    if unseen:
        raise AssertionError(f"probe control: the fake cargo did not see the exported variables: {unseen}")
    rows = seen[1:]
    leaked = sorted({name for row in rows for name in row.split()})
    if rc != 0 or len(rows) < 10 or leaked:
        raise AssertionError(
            f"matrix rows inherited the caller's MIND* variables: "
            f"rc={rc} rows={len(rows)} leaked={leaked}"
        )


# --- Lockfile / cargo-call scanning for check_release_gating.py (rule R7) ---
ROOT = Path(__file__).resolve().parents[1]
LOCKFILE = "Cargo.lock"
# A cargo (or cross) call: optional `+toolchain` / global flags, then the subcommand.
CARGO_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])(?:cargo|cross)((?:\s+[+-]\S+)*)\s+([A-Za-z][A-Za-z0-9_-]*)"
    r"(?![A-Za-z0-9_-])"
)
# Subcommands that never resolve the dependency graph. Every other subcommand,
# plugins included, must be locked: a list of the RESOLVING ones missed `deny`.
NON_RESOLVING = frozenset({"fmt", "help", "version"})
LOCK_FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])--(?:locked|frozen)(?![A-Za-z0-9_-])")
LOCK_EXEMPT_RE = re.compile(r"^#\s*lockfile-exempt:\s*(\S.{19,})$")


def unlocked_cargo_commands(path: Path) -> tuple[list[str], list[str]]:
    """(unlocked resolving commands, stale exemptions) in one workflow's run blocks."""
    from gate_runner_wiring_lint import (  # local: keeps this module free of a top-level lint import
        join_continuations,
        run_block_lines,
        split_segments,
        strip_shell_comment,
    )

    unlocked: list[str] = []
    stale: list[str] = []
    exempt_at: int | None = None
    for lineno, cmd in join_continuations(run_block_lines(path.read_text(encoding="utf-8"))):
        if cmd.startswith("#"):
            if LOCK_EXEMPT_RE.match(cmd):
                exempt_at = lineno
            continue
        hits = []
        for seg in split_segments(strip_shell_comment(cmd)):
            for m in CARGO_RE.finditer(seg):
                # Only flags before a bare `--` are cargo's; after it they are libtest's.
                own = re.split(r"\s--(?:\s|$)", seg[m.start():], maxsplit=1)[0]
                if m.group(2) not in NON_RESOLVING and not LOCK_FLAG_RE.search(own):
                    hits.append(f"{path.relative_to(ROOT)}:{lineno}: {seg.strip()}")
                    break
        if exempt_at is not None and not hits:
            stale.append(f"{path.relative_to(ROOT)}:{exempt_at}")
        if exempt_at is None:
            unlocked.extend(hits)
        exempt_at = None
    return unlocked, stale


def lockfile_ignored(gitignore: Path) -> list[str]:
    """Non-negated .gitignore patterns that match the root Cargo.lock."""
    if not gitignore.is_file():
        return []
    hits = []
    for raw in gitignore.read_text(encoding="utf-8").splitlines():
        pat = raw.strip()
        if not pat or pat.startswith(("#", "!")):
            continue
        bare = pat.removeprefix("**/").removeprefix("/").rstrip("/")
        if fnmatch.fnmatchcase(LOCKFILE, bare):
            hits.append(pat)
    return hits


def matrix_rows(job_body: str) -> list[dict[str, str]]:
    """Scalar `- key: value` items of the job's `matrix: include:` list."""
    lines = job_body.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "include:"), None)
    if start is None:
        return []
    base = len(lines[start]) - len(lines[start].lstrip())
    rows: list[dict[str, str]] = []
    for ln in lines[start + 1:]:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if len(ln) - len(ln.lstrip()) <= base:
            break
        m = re.match(r"^(-\s+)?([A-Za-z0-9_-]+):\s*(.*?)\s*$", s)
        if not m:
            continue
        if m.group(1) or not rows:
            rows.append({})
        rows[-1][m.group(2)] = m.group(3).strip("\"'")
    return rows


# --- The files of a release: rule R12 and `--files` of check_release_gating.py ---
RELEASE_FILES = ".github/release-files.tsv"
ARCHIVE_RE = re.compile(r"mindc-[a-z0-9-]+\.(?:tar\.gz|zip)(?![a-z])")
FILES_GATE = "run: python3 scripts/run_gate.py scripts/check_release_gating.py --files artifacts --hashes hashes/release-sha256.tsv"
# The lines that a job of release.yml must hold, and the whole `permissions:` block of the job that attests.
RELEASE_JOB_LINES = {
    "macos_universal": ("lipo -create thin/x64/mindc thin/arm64/mindc -output universal/mindc", "archs=$(lipo -archs universal/mindc)"),
    "gate": ('git merge-base --is-ancestor HEAD refs/remotes/origin/main || { echo "RELEASE BLOCKED: the commit of the tag is not on main." >&2; exit 1; }',),
    "attest": ("needs: gate", FILES_GATE, "subject-path: ${{ steps.files.outputs.files }}"),
    "release": ("needs: [gate, attest]", FILES_GATE,
                "fail_on_unmatched_files: true", 'gh attestation verify "$f" --repo "$GITHUB_REPOSITORY" --signer-workflow "$GITHUB_REPOSITORY/.github/workflows/release.yml" --source-ref "$GITHUB_REF" --source-digest "$(git rev-parse HEAD)" </dev/null'),
}
ATTEST_PERMISSIONS = {"contents: read", "id-token: write", "attestations: write", "actions: read"}
ATTEST_RE = re.compile(r"^\s+uses: actions/attest@[0-9a-f]{40} # v", re.M)
# The texts that name release files: the first one names all of them, the others no file that is not in the list.
RELEASE_TEXTS = ("docs/install.md", "README.md", "scripts/install.sh", "scripts/install.ps1")


def release_archives(root: Path) -> list[str]:
    """The archives of the one list of release files. Each has a file `<archive>.sha256` beside it."""
    lines = (root / RELEASE_FILES).read_text(encoding="utf-8").splitlines()
    rows = [ln.split("\t") for ln in lines if ln.strip() and not ln.startswith("#")]
    names = [r[0] for r in rows]
    if not names or len(set(names)) != len(names) or any(len(r) != 3 or not ARCHIVE_RE.fullmatch(r[0]) for r in rows):
        raise SystemExit(f"{RELEASE_FILES}: a row is `<archive>\\t<platform>\\t<architecture>`, one for each archive")
    return names


def release_path(folder: Path, name: str) -> Path:
    """The place of one release file: the folder of its own build leg when there is one, else `folder` itself."""
    leg = folder / name.split(".")[0]
    return (leg if leg.is_dir() else folder) / name


def release_dir_faults(folder: Path, archives: list[str]) -> list[str]:
    """Each listed archive and its .sha256 is in its place, has bytes, and the two agree; no other archive is there, and beside the leg folders no other file."""
    faults = []
    wanted = {name + suffix for name in archives for suffix in ("", ".sha256")}
    for name in archives:
        absent = [n for n in (name, f"{name}.sha256") if not (p := release_path(folder, n)).is_file() or not p.stat().st_size]
        faults += [f"{n} is missing or empty in {folder}" for n in absent]
        if not absent:
            digest = hashlib.sha256(release_path(folder, name).read_bytes()).hexdigest()
            line = release_path(folder, f"{name}.sha256").read_text(encoding="utf-8").replace(" *", "  ").split()
            if line != [digest, name]:
                faults.append(f"{name}.sha256 does not hold the SHA-256 of {name}")
    if folder.is_dir():
        found = [p for p in sorted(folder.rglob("*")) if p.is_file() and (p.parent == folder or ARCHIVE_RE.match(p.name))]
        faults += [f"{p.name} is not in {RELEASE_FILES}" for p in found if p.name not in wanted]
        faults += [f"{p.relative_to(folder)} is not in the folder of its own build leg" for p in found
                   if p.name in wanted and p != release_path(folder, p.name)]
    return faults


def _release_dir_controls(archives: list[str]) -> list[str]:
    """The controls below for one folder, then for one folder for each build leg, where a file of another leg is red too."""
    green = _one_layout_controls(archives, legs=False) + _one_layout_controls(archives, legs=True)
    with tempfile.TemporaryDirectory(prefix="release-files-") as tmp:
        folder = Path(tmp)
        _write_release(folder, archives, legs=True)
        (folder / archives[1].split(".")[0] / archives[0]).write_bytes(b"x")
        if len(release_dir_faults(folder, archives)) != 1:
            green.append("control: the files gate is green with a file of one leg in the folder of another leg")
    return green


def _write_release(folder: Path, archives: list[str], legs: bool) -> None:
    for name in archives:
        if legs:
            (folder / name.split(".")[0]).mkdir()
        release_path(folder, name).write_bytes(name.encode())
        release_path(folder, f"{name}.sha256").write_text(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}\r\n", encoding="utf-8")


def _one_layout_controls(archives: list[str], legs: bool) -> list[str]:
    """A folder with every file is green; without any ONE file, with one changed byte or with one more file it is red."""
    with tempfile.TemporaryDirectory(prefix="release-files-") as tmp:
        folder = Path(tmp)
        _write_release(folder, archives, legs)
        if release_dir_faults(folder, archives):
            return [f"control: a complete folder is refused: {release_dir_faults(folder, archives)}"]
        green = []
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            data = path.read_bytes()
            path.unlink()
            if not any(f.startswith(f"{path.name} is missing") for f in release_dir_faults(folder, archives)):
                green.append(f"without {path.name}")
            path.write_bytes(data)
        release_path(folder, archives[0]).write_bytes(b"x" + archives[0].encode()[1:])
        if len(release_dir_faults(folder, archives)) != 1:
            green.append("one changed byte")
        release_path(folder, archives[0]).write_bytes(archives[0].encode())
        for n, other in enumerate(("mindc-other-x64.zip", "other.txt", ".other"), 1):
            (folder / other).write_bytes(b"x")
            if len(release_dir_faults(folder, archives)) != n:
                green.append(f"with {other}, which is not in the list")
    return [f"control: the files gate is green {case}" for case in green]


def _release_job_faults(archives: list[str], jobs: dict[str, str]) -> list[str]:
    """The release build packs exactly the listed archives, and release.yml attests and publishes what the files gate passed."""
    other = "\n".join(body for jid, body in jobs.items() if jid != "build")
    built = [f"{r.get('artifact')}.{r.get('ext')}" for r in matrix_rows(jobs.get("build", ""))]
    built += sorted(set(re.findall(r"^\s+archive: (mindc-\S+)$", other, re.M)))
    faults = [] if sorted(built) == sorted(archives) else [f"release-build.yml packs {sorted(built)}, {RELEASE_FILES} has {sorted(archives)}"]
    for jid, wanted in RELEASE_JOB_LINES.items():
        lines = [ln.strip() for ln in jobs.get(jid, "").splitlines()]
        faults += [f"job `{jid}` of release.yml has no line `{want}`" for want in wanted if want not in lines]
        faults += [f"job `{jid}` of release.yml can pass a red step: `{ln}`" for ln in lines if re.match(r"(- )?(if|continue-on-error):", ln)]
    published = re.findall(r"^\s+artifacts/(\S+)$", jobs.get("release", ""), re.M)
    listed = [f"{n.split('.')[0]}/{n}{suffix}" for n in archives for suffix in ("", ".sha256")]
    if published != listed:
        faults.append(f"job `release` of release.yml publishes {published}, {RELEASE_FILES} gives {listed}")
    attest = jobs.get("attest", "")
    if not ATTEST_RE.search(attest):
        faults.append("job `attest` of release.yml does not run actions/attest at a commit SHA with its version beside it")
    held = {ln.split("#")[0].strip() for ln in blocks(attest, 4).get("permissions", "").splitlines()} - {""}
    if held != ATTEST_PERMISSIONS:
        faults.append(f"job `attest` of release.yml has the permissions {sorted(held)}, not {sorted(ATTEST_PERMISSIONS)}")
    return faults


def release_list_faults(root: Path, jobs: dict[str, str]) -> list[str]:
    """Rule R12, with its red controls: each planted change must be refused."""
    archives = release_archives(root)
    faults = _release_job_faults(archives, jobs) + _release_dir_controls(archives)
    for rel in RELEASE_TEXTS:
        named = set(ARCHIVE_RE.findall((root / rel).read_text(encoding="utf-8")))
        absent = set(archives) - named if rel == RELEASE_TEXTS[0] else set()
        faults += [f"{rel} does not name {n}" for n in sorted(absent)]
        faults += [f"{rel} names {n}, which is not in {RELEASE_FILES}" for n in sorted(named - set(archives))]
    if faults:
        return faults
    planted = {f"the list without {n}": ([a for a in archives if a != n], jobs) for n in archives}
    planted |= {f"job {jid} without `{want}`": (archives, jobs | {jid: jobs[jid].replace(want, "")})
                for jid, lines in RELEASE_JOB_LINES.items() for want in lines}
    planted |= {f"a release without {n}": (archives, jobs | {"release": re.sub(rf"(?m)^\s+artifacts/\S+/{re.escape(n)}\n", "", jobs["release"])}) for n in archives}
    planted["contents: write for the attestation"] = (archives, jobs | {"attest": jobs["attest"].replace("contents: read", "contents: write")})
    planted["an attestation action by tag"] = (archives, jobs | {"attest": re.sub(r"(actions/attest@)\S+", r"\1v4", jobs["attest"])})
    return [f"the planted change `{name}` is not refused" for name, case in planted.items() if not _release_job_faults(*case)]


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    try:
        if len(sys.argv) != 2:
            raise ValueError("usage: workflow_scan.py {--self-test|cargo_test_matrix|run_cargo_test_matrix}")
        if sys.argv[1] == "--self-test":
            raise SystemExit(_self_test())
        if sys.argv[1] == "cargo_test_matrix":
            jobs = workflow_jobs(root / ".github/workflows/ci.yml")
            for row in cargo_test_matrix(jobs.get("build_test", "")):
                print(json.dumps(row, separators=(",", ":")))
        elif sys.argv[1] == "run_cargo_test_matrix":
            raise SystemExit(run_cargo_test_matrix(root))
        else:
            raise ValueError(f"unknown workflow_scan command: {sys.argv[1]!r}")
    except (KeyError, OSError, ValueError) as exc:
        print(f"workflow_scan: FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
