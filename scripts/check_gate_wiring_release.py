#!/usr/bin/env python3
"""Release limits of the 0.10.5 close-out, checked by scripts/check_gate_wiring.py (moved out of it: that file is at its limit).

A limit only goes down. A file that is not tracked is not measured here: its own gate fails on it. Every text check reads
the CODE of a job (comment lines dropped, continuation lines joined): a word in a comment is not a step.

Rule R-GUARD: the guards are stdlib text readers (no YAML parser exists on both hosts), so a guard
never searches for a bad form. PIN: the unit is the whole file, and its text is the BYTES of the file (nothing dropped, nothing
stripped, no newline translated): the sha256 of each of the 10 files of PIN_FILES equals its row in scripts/release_pins.tsv.
SUBSET: each line of the job and of the workflow header is `key:`, `key: value` or `- scalar` with a plain key, and no value
starts with `{ & * ! <<`. RESIDUE: after the removal of each token of the table (the `token` rows of the same file) the self-host
job outside its header, its build step and its last step holds no `MINDC` or `MIND_BIN`, in each line also a `#` line.
`python3 scripts/check_gate_wiring_release.py --print-pins DATE` prints the 10 pin rows (the sha256 of the bytes of each file).
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

CI = ".github/workflows/ci.yml"
RELEASE = ".github/workflows/release-build.yml"
# Each limit is the measured line count of the close-out head: a file can not grow again without a red gate, and a limit only goes down.
FILE_LINE_LIMITS = ((CI, 2526), ("tests/fixtures/native_lane_string_rows/programs.txt", 3891),
                    ("tests/fixtures/native_lane_string_rows/programs_0105.txt", 655), ("docs/identity_coverage.toml", 417),  # 3 lines for each std module
                    ("scripts/check_gate_wiring.py", 740), ("scripts/run_gate.py", 800), ("scripts/test_gate_wiring.py", 793),
                    ("scripts/test_release_limits.py", 374), ("scripts/check_gate_wiring_release.py", 361),
                    ("examples/mindc_mind/native_lane_value_shapes_smoke.py", 765))
PART_LINE_LIMIT = 400  # each file of the three conformance gates and its parts
PART_GLOBS = ("examples/mindc_mind/*lang_conformance*.py", "examples/mindc_mind/*native_canary*.py")
# The run_gate calls with a --timeout above 900 s: all of them are in v0.10.4. A new one runs as shards under 600 s.
LONG_TIMEOUT_CALLS = {("native_lane_op_differential_smoke.py", "--paths"), ("native_lane_op_differential_smoke.py", "--compiler"),
                      ("native_lane_value_shapes_smoke.py", "--string-rows"), ("native_lane_value_shapes_smoke.py", "--identity-vs"),
                      ("native_lane_value_shapes_smoke.py", "--string-rows-selftest"), ("mindfuzz_self_host.py", "--seed"),
                      ("self_host_native_alloc_bounded_smoke.py", "--base-compiler"), ("self_host_native_shadow_scope_smoke.py", "--bridge")}
_GATE_CALL = re.compile(r"run_gate\.py((?:\s+--(?:min-asserted|timeout|jobs)\s+\d+)*)\s+(\S+)(?:\s+(--[\w-]+))?")
_MINDC_BUILD = re.compile(r'cargo build\b[^\n]*--bin mindc\b[^\n]*--features "([^"]*)"')
_COMPILER_NAME = re.compile(r'\bMINDC(?:_BIN)?="?([^"\s\\]+)')
_ENV_WRITE = re.compile(r'echo "([A-Z_]+)=([^"]*)" >> "\$GITHUB_ENV"')
_VAR = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
RUNNER_TEMP = "<RUNNER_TEMP>"
WANT_ENV = {"MINDC_REL": f"{RUNNER_TEMP}/mindc-rel", "MINDC_BIN": f"{RUNNER_TEMP}/mindc-rel/mindc"}
# The measured `asserted=` of each gate call of the close-out: a floor is its count, and moves up with it. A pinned call that
# ci.yml no longer holds is a refusal too. (gate file, flag) -> count; the count is checked by the K2 run of the lane head.
FLOOR_PINS = {("lang_conformance_gate.py", ""): 297, ("lang_conformance_gate.py", "--self-test"): 91,
              ("lang_conformance_cd_gate.py", ""): 297, ("lang_conformance_cd_gate.py", "--self-test"): 67,
              ("native_canary_gate.py", ""): 82, ("native_canary_gate.py", "--self-test"): 101, ("native_canary_gate.py", "--route"): 22}

# A sharded gate runs each shard 1/N to N/N once, and the floors of the shards sum to the count of the whole run (measured):
# script -> (N, whole-run count). A floor that drops, or a shard that is dropped or run twice, shows as a refusal.
SHARD_WHOLE = {"native_lane_value_shapes_smoke.py": (3, 592), "self_host_native_shadow_scope_smoke.py": (3, 81), "pqc_hybrid_ci.sh": (2, 2)}
_SHARD_CALL = re.compile(r"run_gate\.py((?:\s+--(?:min-asserted|timeout|jobs)\s+\d+)*)\s+(\S+)(?:\s+--shard)?\s+(\d+)/(\d+)(?!\d)")
# The seconds that the ci.yml comments of a sharded gate may state: the measured shard times of the record (s1) and the run_gate
# limit. A comment names no quiet host and no load figure: the record has none.
TIMING_RECORD = {"native_lane_value_shapes_smoke.py": {164, 169, 307, 900}, "pqc_hybrid_ci.sh": {436, 395, 900}}
_YAML_COMPILER = re.compile(r"^\s*MINDC(?:_BIN)?:\s*(\S.*?)\s*$", re.M)
_COPY_MODE = re.compile(r"\binstall\s+-m\s+(0?[0-7]{3})\s[^\n]*\bmindc-rel/\"?\s*$", re.M)
_HASH_RECORD = re.compile(r'sha256sum[^\n]*mindc-rel/mindc[^\n]*(?:>|\btee)\s*"?\$RUNNER_TEMP/mindc-rel\.sha256')
_HASH_CHECK = re.compile(r'sha256sum\s+(?:--check|-c)\s+"?\$RUNNER_TEMP/mindc-rel\.sha256')
_REL_VALUE = ("${{ env.MINDC_REL }}/", "$MINDC_REL/", "${MINDC_REL}/")
_REL_SAME = ("${{ env.MINDC_BIN }}", "$MINDC_BIN", "${MINDC_BIN}")


def _code(text: str) -> str:
    """The text with each comment line dropped and each `\\` continuation joined."""
    kept = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    return re.sub(r"\\\n\s*", " ", kept)


def _job(ci: str, name: str) -> str:
    return (re.search(rf"\n  {name}:\n(.*?)\n  [a-z_]+:\n", ci, re.S) or [0, ""])[1]


def _later_env(job_code: str, failures: list[str]) -> dict[str, str]:
    """The environment that a LATER step gets from the `>> "$GITHUB_ENV"` lines of the job. A step reads only what the steps
    before it wrote: a value that names a variable written in its own step reads it empty (RUNNER_TEMP stays symbolic)."""
    env = {"RUNNER_TEMP": RUNNER_TEMP}
    for step in re.split(r"\n      - ", job_code):
        writes = {}
        for key, value in _ENV_WRITE.findall(step):
            for var in (a or b for a, b in _VAR.findall(value)):
                if var not in env:
                    failures.append(f"release limits: the export of {key} reads ${var}, which is empty in later steps "
                                    "(write the path out: a $GITHUB_ENV line reaches only the steps after its own)")
            writes[key] = _VAR.sub(lambda m: env.get(m.group(1) or m.group(2), ""), value)
        env.update(writes)
    return env


def _feature_sets(code: str) -> list[frozenset[str]]:
    return [frozenset(f.split()) for f in _MINDC_BUILD.findall(code)]


def check_shards(code: str, failures: list[str]) -> None:
    """Each sharded gate call: the shard set is complete and the floors of the shards sum to the whole-run count."""
    got: dict[str, list[tuple[int, int, int]]] = {}
    for opts, script, k, n in _SHARD_CALL.findall(code):
        floor = int((re.search(r"--min-asserted\s+(\d+)", opts) or [0, 0])[1])
        got.setdefault(script.rsplit("/", 1)[-1], []).append((int(k), int(n), floor))
    for name, (shards, whole) in SHARD_WHOLE.items():
        calls = got.pop(name, [])
        if sorted((k, n) for k, n, _ in calls) != [(k, shards) for k in range(1, shards + 1)]:
            failures.append(f"release limits: {name} must run each shard 1/{shards} to {shards}/{shards} once, ci.yml has "
                            f"{sorted((k, n) for k, n, _ in calls)}")
        elif (total := sum(f for _, _, f in calls)) < whole:
            failures.append(f"release limits: the {name} shard floors sum to {total}, below the {whole} of the whole run")
    for name in sorted(got):
        failures.append(f"release limits: {name} runs as shards with no pinned whole-run count (SHARD_WHOLE)")


def check_timing_comments(ci: str, failures: list[str]) -> None:
    """A comment of a sharded gate step states only seconds of the record, and no quiet host."""
    for step in re.split(r"\n      - ", ci):
        hit = _SHARD_CALL.search(_code(step))
        if not hit or (name := hit.group(2).rsplit("/", 1)[-1]) not in TIMING_RECORD:
            continue
        note = " ".join(ln.strip(" #") for ln in step.splitlines() if ln.lstrip().startswith("#"))
        if "quiet host" in note:
            failures.append(f"release limits: the {name} step comment claims a quiet host: the shard times are of s1 under load")
        for sec in sorted({int(m) for m in re.findall(r"(\d+) s\b", note)} - TIMING_RECORD[name]):
            failures.append(f"release limits: the {name} step comment states {sec} s, which is not in the record {sorted(TIMING_RECORD[name])}")


def check_release_copy(host: str, failures: list[str]) -> None:
    """The build step makes a read-only copy and records its hash; the last step of the job checks the hash again."""
    steps = re.split(r"\n      - ", host)
    build = next((st for st in steps if "cargo build" in st and "--bin mindc" in st), "")
    mode = _COPY_MODE.search(build)
    if not mode or int(mode.group(1), 8) & 0o222:
        failures.append("release limits: the build step must make the read-only copy with `install -m <mode without write bits>` "
                        "into $RUNNER_TEMP/mindc-rel/")
    if not _HASH_RECORD.search(build):
        failures.append("release limits: the build step must write the hash of the copy to $RUNNER_TEMP/mindc-rel.sha256")
    if not _HASH_CHECK.search(steps[-1]):
        failures.append("release limits: the hash check must be the last step of the self-host job "
                        "(`sha256sum --check $RUNNER_TEMP/mindc-rel.sha256`)")


def check_yaml_compiler(ci: str, host: str, failures: list[str]) -> None:
    """A `MINDC:` / `MINDC_BIN:` env key (a step, the job or the workflow) names the copy, never another compiler."""
    for text in (ci.split("\njobs:", 1)[0], host):
        for raw in _YAML_COMPILER.findall(text):
            value = raw.strip("\"'")
            if not value.startswith(_REL_VALUE) and value not in _REL_SAME:
                failures.append(f"release limits: the self-host job names a compiler outside $MINDC_REL: {value}")

PINS_TSV = "scripts/release_pins.tsv"
JOB = "mindcraft_self_host"
# The files with a pin row (R-GUARD, PIN): the workflow, 6 local actions of the self-host job, mind-loops, mind-modules and their user.
PIN_FILES = (CI, *(f".github/actions/{a}/action.yml" for a in ("install-mlir-toolchain", "nonempty-artifact", "qemu-user",
                   "rust-nightly", "seed-ledger", "verify-toolchain", "std-example-programs", "mind-loops", "mind-modules")))
# The units that RESIDUE does not read (their text is a pin of the same file): the job header, the build step and the last step.
RESIDUE_SKIP = (f"{JOB}/header", f"{JOB}/step:Build mindc (MLIR backend)",
                f"{JOB}/step:Release mindc is the file that the build step copied")
_BLOCK_HEAD = re.compile(r"[|>](?:[+-][1-9]?|[1-9][+-]?)?\s*(?:#.*)?")
_KEY = re.compile(r"[A-Za-z0-9_.-]+:(?: +(.*))?")
_QUOTED = re.compile(r"\"(?:[^\"\\]|\\.)*\"\s*(?:#.*)?|'(?:[^']|'')*'\s*(?:#.*)?")
_BAD_START = ("{", "&", "*", "!", "<<", "?", "%", "@", "`")
_GUARDED = re.compile(r"MINDC|MIND_BIN")


def read(p: Path) -> str:
    """The text of a file as its bytes are: `read_text` turns CR and CR LF into LF, so a text check would not see them."""
    return p.read_bytes().decode("utf-8")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_code(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#")


def _job_span(lines: list[str], job: str) -> tuple[int, int] | None:
    """[start, end) of `  job:` up to the next job key."""
    starts = [i for i, ln in enumerate(lines) if ln.rstrip() == f"  {job}:"]
    if len(starts) != 1:
        return None
    nxt = next((i for i in range(starts[0] + 1, len(lines)) if re.fullmatch(r"  [A-Za-z_][\w-]*:\s*", lines[i])), len(lines))
    return starts[0], nxt


def unit_span(lines: list[str], unit: str) -> tuple[int, int] | None:
    """[start, end) of a unit that RESIDUE skips, or None when it is absent or not unique. Units: `top/env`, `<job>/header` (each line of the
    job before `steps:`), `<job>/step:<name>` (from its `- name:` line, which occurs exactly once in the job, to the next step)."""
    scope, _, what = unit.partition("/")
    if scope == "top":
        starts = [i for i, ln in enumerate(lines) if ln.rstrip() == "env:"]
        if len(starts) != 1:
            return None
        return starts[0], next((i for i in range(starts[0] + 1, len(lines)) if re.match(r"[^\s#]", lines[i])), len(lines))
    job = _job_span(lines, scope)
    if job is None:
        return None
    if what == "header":
        end = next((i for i in range(job[0], job[1]) if lines[i].rstrip() == "    steps:"), None)
        return None if end is None else (job[0], end)
    name = what[len("step:"):] if what.startswith("step:") else None
    starts = [i for i in range(*job) if name and re.fullmatch(rf"(\s*)- name: {re.escape(name)}\s*", lines[i])]
    if len(starts) != 1:
        return None
    col = _indent(lines[starts[0]])
    return starts[0], next((i for i in range(starts[0] + 1, job[1]) if _is_code(lines[i]) and _indent(lines[i]) <= col), job[1])


def subset_problems(lines: list[str]) -> list[str]:
    """R-GUARD SUBSET: each line outside a block scalar is `<key>:`, `<key>: <value>` or `- <scalar>` (a `- ` may come before a
    key), with a plain key; a value does not start with `{ & * ! <<`. Each other line is `unreadable form`."""
    bad, block = [], None
    for no, line in enumerate(lines, 1):
        text = line.rstrip()
        ind, body = _indent(text), text.lstrip()
        if not body or (block is not None and ind > block):
            continue
        block = None
        if body.startswith("#"):
            continue
        dash = body.startswith("- ")
        rest = body[2:].lstrip() if dash else body
        key = _KEY.fullmatch(rest)
        value = ((key.group(1) or "") if key else rest).strip()
        why = ""
        if not key and not dash:
            why = "not a key and not a list item"
        elif _BLOCK_HEAD.fullmatch(value):
            block = ind + (len(body) - len(rest)) if key else ind
        elif value.startswith(_BAD_START):
            why = f"a value starts with {value[:2]!r}"
        elif not key and (not value or (not _QUOTED.fullmatch(value) and (re.search(r":(\s|$)", value) or value[0] in "'\""))):
            why = "a mapping, a quoted key or a broken quote in a list scalar"
        if why:
            bad.append(f"line {no}: unreadable form ({why}): {body[:90]}")
    return bad


def _read_pins(root: Path, failures: list[str]) -> tuple[list[list[str]], list[list[str]]]:
    path = root / PINS_TSV
    if not path.is_file():
        failures.append(f"release limits: {PINS_TSV} is missing (the pin and token rows of rule R-GUARD)")
        return [], []
    pins, tokens = [], []
    for raw in read(path).split("\n"):
        row = raw.split("\t")
        if not raw.strip() or raw.startswith("#"):
            continue
        if row[0] == "pin" and len(row) == 6:
            pins.append(row[1:])
        elif row[0] == "token" and len(row) == 5:
            tokens.append(row[1:])
        else:
            failures.append(f"release limits: {PINS_TSV} has a row of no known kind: {raw[:80]!r}")
    return pins, tokens


def check_pins(root: Path, pins: list[list[str]], failures: list[str]) -> None:
    """R-GUARD PIN: the pin rows are exactly the files of PIN_FILES, and the sha256 of the bytes of each file equals its row."""
    if sorted(p[0] for p in pins) != sorted(PIN_FILES) or any(p[1] != "file" for p in pins):
        failures.append("release limits: the pin rows are not exactly the 10 files")
    for file, _unit, sha, _date, _row in pins:
        path = root / file
        got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
        if got != sha:
            failures.append(f"release limits: pinned file {file} is not the pinned text (pin {sha[:12]}, bytes {got[:12]}): "
                            "a pin row changes only in the commit that changes its file")


def check_residue(lines: list[str], job: tuple[int, int], skip: list[tuple[int, int]], tokens: list[list[str]],
                  failures: list[str]) -> None:
    """R-GUARD RESIDUE: in the job outside the skipped spans, after the removal of each token of the table, no MINDC or MIND_BIN
    is left. Each line is read, also a `#` line: in a `run: |` block it is run text, and a text reader can not tell it from YAML."""
    table = [re.compile(rx) for _name, rx, _date, _row in tokens]
    for no in range(*job):
        if any(a <= no < b for a, b in skip):
            continue
        left = lines[no]
        for rx in table:
            left = rx.sub("\0", left)
        if _GUARDED.search(left):
            failures.append(f"release limits: line {no + 1} of {JOB} holds MINDC or MIND_BIN outside the token table: {lines[no].strip()[:100]}")


def check_text_guards(root: Path, ci: str, failures: list[str]) -> None:
    """SUBSET on the job and the workflow header, the pin rows and RESIDUE in the job outside the three skipped spans."""
    lines = ci.split("\n")
    pins, tokens = _read_pins(root, failures)
    job = _job_span(lines, JOB)
    head = next((i for i, ln in enumerate(lines) if ln.rstrip() == "jobs:"), len(lines))
    for scope, part in (("the workflow header", lines[:head]), (f"job {JOB}", lines[job[0]:job[1]] if job else [])):
        failures.extend(f"release limits: SUBSET, {scope}, {p}" for p in subset_problems(part))
    check_pins(root, pins, failures)
    spans = [unit_span(lines, u) for u in RESIDUE_SKIP]
    for unit, span in zip(RESIDUE_SKIP, spans):
        if span is None:
            failures.append(f"release limits: RESIDUE span {unit} is absent or occurs more than once")
    if job is None:
        failures.append(f"release limits: job {JOB} is absent or occurs more than once")
    elif tokens:
        check_residue(lines, job, [sp for sp in spans if sp], tokens, failures)
    else:
        failures.append(f"release limits: {PINS_TSV} has no token row: RESIDUE has no table")


def check_release_limits(root: Path, failures: list[str]) -> None:
    """File sizes, the shard rule for long gate timeouts, the conformance build and ran=2 pin, the own release binary."""
    for rel, cap in FILE_LINE_LIMITS:
        if (root / rel).is_file() and (n := (root / rel).read_bytes().count(b"\n")) > cap:
            failures.append(f"release limits: {rel} has {n} lines, above {cap}")
    for f in sorted(p for g in PART_GLOBS for p in root.glob(g)):
        if (n := f.read_bytes().count(b"\n")) > PART_LINE_LIMIT:
            failures.append(f"release limits: {f.name} has {n} lines, above {PART_LINE_LIMIT}: split it into parts")
    if not (root / CI).is_file():  # no text for the checks below: the pin line names the file
        return check_pins(root, _read_pins(root, failures)[0], failures)
    ci = read(root / CI)
    for opts, script, flag in _GATE_CALL.findall(re.sub(r"\\\n\s*", " ", ci)):
        if int((re.search(r"--timeout\s+(\d+)", opts) or [0, 0])[1]) > 900 and (script.rsplit("/", 1)[-1], flag) not in LONG_TIMEOUT_CALLS:
            failures.append(f"release limits: {script} {flag} has a --timeout above 900 s; run it as shards under 600 s")
    if "MIND_GATE_TIMEOUT" in _code(ci): failures.append("release limits: MIND_GATE_TIMEOUT in ci.yml raises the 900 s limit of every gate; split the gate")  # noqa: E701
    conf = _code(_job(ci, "conformance"))
    source = root / RELEASE  # the build of the release binary is the source of truth for the feature set
    released = {fs for fs in _feature_sets(_code(source.read_text(encoding="utf-8"))) if fs} if source.is_file() else set()
    if len(released) != 1 or _feature_sets(conf) != list(released):
        failures.append("release limits: the conformance job must build the feature set of the release binary "
                        "(the one `--features` list of release-build.yml) in a `cargo build ... --bin mindc` line")
    if 'ran=2 "*) ;;' not in conf:
        failures.append("release limits: the conformance job must pin ran=2")
    host = _code(_job(ci, "mindcraft_self_host"))
    env = _later_env(host, failures)
    if "MINDC_BIN" not in env:
        failures.append("release limits: the self-host build step must export MINDC_BIN to every later step")
    for key, want in WANT_ENV.items():
        if key in env and env[key] != want and not any("empty in later steps" in f and f"export of {key}" in f for f in failures):
            failures.append(f"release limits: {key} for the later steps must be {want.replace(RUNNER_TEMP, '$RUNNER_TEMP')}, "
                            f"it is {env[key].replace(RUNNER_TEMP, '$RUNNER_TEMP')} (the read-only copy of the release build)")
    for value in _COMPILER_NAME.findall("\n".join(ln for ln in host.splitlines() if "$GITHUB_ENV" not in ln)):
        if not value.startswith(("$MINDC_REL/", "${MINDC_REL}/")) and value not in ("$MINDC_BIN", "${MINDC_BIN}"):
            failures.append(f"release limits: the self-host job names a compiler outside $MINDC_REL: {value}")
    if re.search(r"(?<![-\w])target/release/mindc", host):
        failures.append("release limits: the self-host job reads mindc from target/ (a test build rewrites it): use MINDC_REL")
    check_yaml_compiler(_code(ci), host, failures)
    check_release_copy(host, failures)
    check_shards(_code(ci), failures)
    check_text_guards(root, ci, failures)
    check_timing_comments(ci, failures)
    seen = set()
    for opts, script, flag in _GATE_CALL.findall(re.sub(r"\\\n\s*", " ", ci)):
        pin = FLOOR_PINS.get((script.rsplit("/", 1)[-1], flag))
        floor = int((re.search(r"--min-asserted\s+(\d+)", opts) or [0, 0])[1])
        if pin is not None:
            seen.add((script.rsplit("/", 1)[-1], flag))
            if floor != pin:
                failures.append(f"release limits: {script} {flag} has --min-asserted {floor}, the measured count {pin} is its floor")
    for key in sorted(set(FLOOR_PINS) - seen):
        failures.append(f"release limits: ci.yml has no gate call of {key[0]} {key[1]} (its floor is pinned at {FLOOR_PINS[key]})")


if __name__ == "__main__" and sys.argv[1:2] == ["--print-pins"]:  # `--print-pins [date]`: the 10 pin rows of the head (paste them into the TSV)
    for f in PIN_FILES:
        print("\t".join(("pin", f, "file", hashlib.sha256(Path(f).read_bytes()).hexdigest(), (sys.argv[2:3] or ["DATE"])[0], "ROW")))
