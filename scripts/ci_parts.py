#!/usr/bin/env python3
"""The parts of a long ci.yml job and the shards of a test tier: each unit of work runs in exactly one place.

A long job runs as parts, for wall time only: no test is lost, repeated or weakened. scripts/gate_split_wiring.py runs
`problems` on every workflow and `self_test` inside the --self-test of scripts/gate_runner_wiring_lint.py (job sdlc_integrity). Three rules:

  shards  `scripts/exec_semantics_gate.sh <tier> --shard K/N`: each test target of the tier is in exactly one shard of
          scripts/exec_shards.tsv, and ci.yml runs each shard once. The target list comes from tests/ and Cargo.toml here,
          and each shard run compares it with the list of cargo itself (`--cargo`), so neither list can lose a target alone.
          A new test file needs no row: the hash of its name gives its shard. A target that is too long for one shard
          is split by test (one `split` row for each `#[test]`, run with `--exact`): a test with no row is red.
  parts   a job with a `part: [1, .., n]` matrix axis runs each of its steps in one part (`if: matrix.part == K`), in all
          but one part (`!=`), or in every part (no condition). A step whose part is gone is a problem, never a skip.
  runs    build_test runs all test binaries once for each feature set of NEEDED, compared after the feature graph of
          Cargo.toml: two names of one set are the same binaries, so one run is enough, and a set without a run is red.

`python3 scripts/ci_parts.py --tier-shard TIER K/N [--cargo]` prints the test floor and then the targets of one shard.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import tomllib
import zlib
from pathlib import Path

import cfg_gate_wiring_lint as cfg
import ci_prior_run
from workflow_scan import blocks, cargo_test_matrix, workflow_jobs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "mindc_mind"))
from _selfhost_sources import start_child  # noqa: E402  the one process start of the harness

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
SHARDS = ROOT / "scripts" / "exec_shards.tsv"
SHARD_CALL = re.compile(r"scripts/exec_semantics_gate\.sh (\w+) --shard (\$\{\{ matrix\.part \}\}|\S+)/(\d+)")
# cross-module-imports includes std-surface, so its run is the run of both. Without that line of Cargo.toml it needs its own.
NEEDED = ("", "std-surface", "cross-module-imports", "std-surface,cross-module-imports", "autodiff", "mlir-lowering", "cpu-buffers")
UNIT_KINDS = {"bin": "@bins", "lib": "@lib", "rlib": "@lib", "cdylib": "@lib", "staticlib": "@lib"}


def shard_table(tier: str) -> tuple[int, list[tuple[str, int]], dict[int, int]]:
    """(N, the pins, the floor of each shard) of the tier; N is 0 when the tier has no shards."""
    rows = [ln.split("\t") for ln in SHARDS.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    rows = [r for r in rows if r[1] == tier]
    return (sum(int(r[2]) for r in rows if r[0] == "shards"), [(r[2], int(r[3])) for r in rows if r[0] == "pin"],
            {int(r[2]): int(r[3]) for r in rows if r[0] == "floor"})


def split_table(tier: str) -> dict[str, list[tuple[int, str]]]:
    out: dict[str, list[tuple[int, str]]] = {}
    for r in (ln.split("\t") for ln in SHARDS.read_text(encoding="utf-8").splitlines()):
        if r[:2] == ["split", tier]:
            out.setdefault(r[2], []).append((int(r[3]), r[4]))
    return out


def test_names(target: str, tests: Path = cfg.TESTS) -> list[str]:
    return re.findall(r"^#\[test\]\n(?:#\[.*\]\n)*fn (\w+)", (tests / f"{target}.rs").read_text(encoding="utf-8"), re.M)


def split_problems(splits: dict[str, list[tuple[int, str]]], targets: list[str], pins: list[tuple[str, int]], n: int,
                   tests: Path = cfg.TESTS) -> list[str]:
    out = []  # each test of a split target in exactly one shard of 1 to n
    for target, rows in splits.items():
        if target not in targets or target in {t for t, _ in pins}:
            out.append(f"the split target {target} is no test target of the tier, or it is pinned too")
            continue
        have, listed = test_names(target, tests), [t for _, t in rows]
        out += [f"test {target}::{t} is in {listed.count(t) or 'no'} shard(s), want 1" for t in have if listed.count(t) != 1]
        out += [f"a split row names {target}::{t}, which is no test" for t in sorted(set(listed) - set(have))]
        out += [f"a split row of {target} names shard {k}, the tier has {n}" for k, _ in rows if not 1 <= k <= n]
    return out


def split_lists(targets: list[str], n: int, pins: list[tuple[str, int]], splits: dict) -> list[list[str]]:
    lists = shard_lists([t for t in targets if t not in splits], n, pins)
    for target, rows in splits.items():
        for k in sorted({k for k, _ in rows if 1 <= k <= n}):
            lists[k - 1].append(target)
    return lists


def tier_features(tier: str) -> set[str]:
    named = dict(cfg.TIER_FEAT_RE.findall(cfg.GATE.read_text(encoding="utf-8")))[tier]
    return cfg.close_over(set(re.split(r"[ ,]+", named)), cfg.feature_deps())


def tier_targets(tier: str, tests: Path = cfg.TESTS) -> list[str]:
    """Every test target of the tier, from the files of tests/ and the [[test]] rows of Cargo.toml."""
    rows = {t["name"]: t for t in tomllib.loads(cfg.CARGO.read_text(encoding="utf-8")).get("test", [])}
    names = {p.stem for p in tests.glob("*.rs")} | {p.parent.name for p in tests.glob("*/main.rs")} | set(rows)
    on = tier_features(tier)
    return ["@bins", "@doc", "@lib"] + sorted(n for n in names if set(rows.get(n, {}).get("required-features", [])) <= on)


def cargo_targets(metadata: dict, on: set[str]) -> list[str]:
    """What `cargo test` runs, from `cargo metadata`. A kind with no shard form (an example with tests) keeps its kind, so it is
    in no shard and the comparison is red."""
    out = set()
    for t in (t for p in metadata["packages"] for t in p["targets"] if set(t.get("required-features", [])) <= on):
        kind = t["kind"][0]
        if t["test"]:
            out.add(t["name"] if kind == "test" else UNIT_KINDS.get(kind, f"{kind}:{t['name']}"))
        if t["doctest"]:
            out.add("@doc")
    return sorted(out)


def shard_lists(targets: list[str], n: int, pins: list[tuple[str, int]]) -> list[list[str]]:
    pinned = {t for t, _ in pins}
    return [[t for t, k in pins if k == s] + [t for t in targets if t not in pinned and zlib.crc32(t.encode()) % n + 1 == s]
            for s in range(1, n + 1)]


def named_targets(tier: str) -> list[str]:
    """The targets that the CRITICAL, QUARANTINE and ENV_TOLERATED rows of the gate script name for the tier."""
    text, out = cfg.GATE.read_text(encoding="utf-8"), []
    for table in ("CRITICAL", "QUARANTINE", "ENV_TOLERATED"):
        body = re.search(rf"^{table}_{tier}=\((?:([^\n]*)\)|\n(.*?)^\))$", text, re.M | re.S)
        for line in (body[1] or body[2] or "").splitlines():
            out += [(quoted or bare).split()[0] for quoted, bare in re.findall(r'"([^"]+)"|([^\s"]+)', line.split("#")[0])]
    return [re.sub(r"^@bin\b.*", "@bins", t) for t in out]


def shard_problems(targets: list[str], lists: list[list[str]], pins: list[tuple[str, int]], floors: dict[int, int],
                   whole: int, named: list[str]) -> list[str]:
    """Each target in exactly one shard, no dead pin, no row for a target that is gone (no shard would judge it), and
    floors that sum to the floor of the whole tier."""
    runs = [t for shard in lists for t in shard]
    out = [f"test target {t} is in {runs.count(t) or 'no'} shard(s), want 1" for t in targets if runs.count(t) != 1]
    out += [f"a pin names {t}, which is no test target of the tier" for t in sorted({t for t, _ in pins} - set(targets))]
    out += [f"a CRITICAL, QUARANTINE or ENV_TOLERATED row names {t}, which is no test target of the tier" for t in sorted(set(named) - set(targets))]
    if sorted(floors) != list(range(1, len(lists) + 1)) or sum(floors.values()) != whole:
        out.append(f"the shard floors {floors} do not cover shards 1 to {len(lists)} with a sum of {whole}")
    return out


def tier_plan(tier: str, tests: Path = cfg.TESTS) -> tuple[list[list[str]], dict[int, int], list[str]]:
    """(the targets of each shard, the floors, the problems) of the tier in this tree."""
    n, pins, floors = shard_table(tier)
    whole = int(re.search(rf"^FLOOR_TESTS_{tier}=(\d+)", cfg.GATE.read_text(encoding="utf-8"), re.M).group(1))
    targets = tier_targets(tier, tests)
    splits = split_table(tier)
    lists = split_lists(targets, n, pins, splits) if n else []
    once = [[t for t in x if t not in splits] for x in lists]
    rest = [t for t in targets if t not in splits]
    named = [t for t in named_targets(tier) if t not in splits]
    return lists, floors, shard_problems(rest, once, pins, floors, whole, named) + split_problems(splits, targets, pins, n, tests)


def part_problems(job: str, body: str) -> tuple[list[str], list[tuple[str, list[int]]]]:
    """The problems of one job, and (step text, the parts that run it) for each step of a job with parts."""
    code = cfg.code_only(body)
    axis = re.search(r"^        part: \[([\d, ]+)\]$", code, re.M)
    if not axis:
        return ([f"job {job}: a step reads matrix.part, the matrix has no `part: [1, .., n]`"] if "matrix.part" in code else []), []
    parts, out, steps = [int(x) for x in axis.group(1).split(",")], [], []
    if parts != list(range(1, len(parts) + 1)):
        out.append(f"job {job}: the parts are {parts}, want 1 to n without a gap")
    # An include row that matches no axis value is a NEW matrix job with no part: all its steps would be skipped, green.
    axis_os, rows = re.search(r"^        os: \[([^\]]*)\]", code, re.M), re.findall(r"^          - os: (\S+)", code, re.M)
    if "\n        exclude:" in code or ("\n        include:" in code
                                         and (not axis_os or sorted(axis_os.group(1).split(", ")) != sorted(rows))):
        out.append(f"job {job}: the include rows are not the values of the `os` axis, once each (or a row is excluded)")
    title = blocks(body, 4).get("name", "").split("\n")[0]
    if "${{" in title and "matrix.part" not in title:
        out.append(f"job {job}: two parts have the same check name; put matrix.part into it")
    for step in re.split(r"^      - ", code.partition("\n    steps:\n")[2], flags=re.M)[1:]:
        cond = (re.search(r"^        if: (.*)$", step, re.M) or ["", ""])[1]
        test = re.findall(r"matrix\.part (==|!=) (\d+)(?!\d)", cond)
        if cond.count("matrix.part") != len(test) or len(test) > 1 or (test and ("||" in cond or int(test[0][1]) not in parts)):
            out.append(f"job {job}: step {step.splitlines()[0]!r} runs in no known part (if: {cond})")
        steps.append((step, [p for p in parts if not test or (p == int(test[0][1])) == (test[0][0] == "==")]))
    out += [f"job {job}: part {p} runs no step of its own" for p in parts if not any(p in r and r != parts for _, r in steps)]
    return out, steps


def call_problems(steps: list[tuple[str, list[int]]]) -> list[str]:
    """A sharded tier call runs shard K in part K, for each K of 1 to N, with the N of the table."""
    out = []
    for step, runs in steps:
        for tier, k, n in SHARD_CALL.findall(step):
            want = shard_table(tier)[0]
            if k != "${{ matrix.part }}" or int(n) != want or runs != list(range(1, want + 1)):
                out.append(f"tier {tier}: the call runs shard {k}/{n} in the parts {runs}, want each shard of 1 to {want} once")
    return out


def run_problems(body: str, deps: dict[str, set[str]]) -> list[str]:
    """The runs of build_test with no selector: each feature set of NEEDED once, none two times."""
    closed = lambda names: frozenset(cfg.close_over(set(re.split(r"[ ,]+", names)) - {""}, deps))
    names: dict[frozenset, list[str]] = {}
    for row in cargo_test_matrix(body):
        if not row["selector"]:
            names.setdefault(closed(str(row["features"])), []).append(str(row["features"]) or "no features")
    out = [f"job build_test: the runs of {' and '.join(x)} are the same binaries; keep the one with the larger set" for x in names.values() if len(x) > 1]
    return out + [f"job build_test: no run of all tests has the features {need or '(none)'}" for need in NEEDED if closed(need) not in names]


def problems(workflows: list[Path]) -> list[str]:
    out = [f"{wf.name}: {p}" for wf in workflows if ci_prior_run.JOB in workflow_jobs(wf) or wf == CI for p in ci_prior_run.wiring_problems(wf)]
    for wf in workflows:
        for job, body in workflow_jobs(wf).items():
            bad, steps = part_problems(job, body)
            bad += call_problems(steps)
            if job == "build_test" and steps:
                bad += run_problems(body, cfg.feature_deps())
            calls = SHARD_CALL.findall(cfg.code_only(body))
            if calls and not steps:
                bad.append(f"job {job}: a sharded tier call in a job without parts")
            for tier in sorted({c[0] for c in calls}):
                lists, _, wrong = tier_plan(tier)
                bad += [f"tier {tier}: {p}" for p in wrong]
                if not wrong:
                    print(f"[PASS] tier {tier}: {sum(map(len, lists))} test targets, each in one of {len(lists)} shards "
                          f"({', '.join(str(len(x)) for x in lists)})")
            if steps and not bad:
                print(f"[PASS] job {job}: {len(steps)} steps, each in one part, in all but one or in all")
            out += [f"{wf.name}: {p}" for p in bad]
    return out


# ---- self-test: the real tree is the green control, and every rule has a planted fault that is red ----

def _ci(*edits: tuple[str, str]) -> str:
    """The problems of the real ci.yml after the edits, as one text. An anchor that is absent is an error, not a green case."""
    text = CI.read_text(encoding="utf-8")
    for old, new in edits:
        assert old in text, f"the anchor of a planted fault is gone from ci.yml: {old!r}"
        text = text.replace(old, new, 1)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "ci.yml").write_text(text, encoding="utf-8")
        return "\n".join(problems([Path(td) / "ci.yml"]))


# A cargo that prints the log of the targets it is asked for, and no target of $FAKE_DROP. $FAKE_RUNS records them.
FAKE_CARGO = r"""#!{py}
import os, sys
args, drop = sys.argv[1:], os.environ.get("FAKE_DROP")
if args[0] == "metadata":
    sys.exit(print(os.environ["FAKE_META"]))
heads = [("@lib", "Running unittests src/lib.rs (t/deps/l-1)")] * ("--lib" in args)
heads += [("@bins", "Running unittests src/bin/mindc.rs (t/deps/mindc-1)")] * ("--bins" in args)
heads += [("@doc", "Doc-tests mind")] * ("--doc" in args)
heads += [(args[i + 1], f"Running tests/{args[i + 1]}.rs (t/deps/x-1)") for i, a in enumerate(args) if a == "--test"]
exact = args[args.index("--exact") + 1:] if "--exact" in args else []
for name, head in (h for h in heads if h[0] != drop):
    if exact:
        head += f"\nrunning {len(exact) - int(os.environ.get('FAKE_LOSE', '0'))} tests"
    print(f"     {head}\ntest result: ok. {os.environ['FAKE_TESTS']} passed; 0 failed; 0 ignored; 0 measured; 0 filtered out")
    open(os.environ["FAKE_RUNS"], "a").write(name + "\n")
sys.exit(101 if os.environ.get("FAKE_DOC_FAILS") and "--doc" in args else 0)
"""


def _shard_run(shard: str, extra_target: str = "", **env: str) -> tuple[int, str, list[str]]:
    """(exit status, output, the targets that ran) of scripts/exec_semantics_gate.sh exec --shard with the cargo above."""
    named = [t for t in tier_targets("exec") if not t.startswith("@")] + [extra_target] * bool(extra_target)
    unit = [{"kind": ["lib"], "name": "l", "test": True, "doctest": True}, {"kind": ["bin"], "name": "b", "test": True, "doctest": False}]
    meta = {"packages": [{"targets": unit + [{"kind": ["test"], "name": t, "test": True, "doctest": False} for t in named]}]}
    with tempfile.TemporaryDirectory() as td:
        cargo, runs = Path(td) / "cargo", Path(td) / "runs"
        cargo.write_text(FAKE_CARGO.replace("{py}", sys.executable), encoding="utf-8")
        cargo.chmod(0o755)
        runs.write_text("", encoding="utf-8")
        full = {**os.environ, "PATH": f"{td}{os.pathsep}{os.environ['PATH']}", "MIND_TIER_LOG_DIR": td, "FAKE_RUNS": str(runs),
                "FAKE_META": json.dumps(meta), "FAKE_TESTS": "30", **env}
        p = start_child(["bash", str(cfg.GATE), "exec", "--shard", shard], cwd=ROOT, env=full, capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr, runs.read_text(encoding="utf-8").split()


def _shard_run_cases(check, n: int, lists: list[list[str]]) -> None:
    green = [_shard_run(f"{k}/{n}") for k in range(1, n + 1)]
    check("the gate script passes each shard", [rc for rc, _, _ in green], [0] * n)
    splits = split_table("exec")
    want_ran = [t for t in tier_targets("exec") if t not in splits] + [t for t, r in splits.items() for _ in {k for k, _ in r}]
    check("the shards of the script run each target once, a split target once a shard", sorted(t for _, _, ran in green for t in ran), sorted(want_ran))
    part = next(iter(splits.values()))[0][0]
    rc, out, _ = _shard_run(f"{part}/{n}", FAKE_LOSE="1")
    check("planted fault, a split target that ran one test less: the gate script is red", (rc != 0, "of the split target" in out), (True, True))
    one = next(t for t in lists[0] if not t.startswith("@"))
    doc = next(k for k, x in enumerate(lists, 1) if "@doc" in x)
    for name, shard, kw, want in (
            ("a target of the shard that cargo did not run", f"1/{n}", {"FAKE_DROP": one}, f"did not run: {one}"),
            ("the doctests that cargo did not run", f"{doc}/{n}", {"FAKE_DROP": "@doc"}, "did not run: @doc"),
            ("a failed doctest call", f"{doc}/{n}", {"FAKE_DOC_FAILS": "1"}, "cargo exited 101"),
            ("a test target that only cargo lists", f"1/{n}", {"extra_target": "outside_tests"}, "outside_tests is in the list of only one"),
            ("fewer tests than the floor of the shard", f"1/{n}", {"FAKE_TESTS": "1"}, "the tier did not prove it ran"),
            ("a shard that the table does not have", f"{n + 1}/{n}", {}, "is none of the"),
            ("another N than the table", f"1/{n + 1}", {}, "is none of the")):
        rc, out, _ = _shard_run(shard, **kw)
        check(f"planted fault, {name}: the gate script is red", (rc != 0, want in out), (True, True))


def self_test(check) -> None:
    """`check(name, got, want)` of scripts/gate_split_wiring.py."""
    ci_prior_run.self_test(check, CI)
    n, pins, floors = shard_table("exec")
    targets, whole = tier_targets("exec"), sum(floors.values())
    splits = split_table("exec")
    whole_targets, shared = [t for t in targets if t not in splits], [t for t, r in splits.items() for _ in {k for k, _ in r}]
    slow, lists = pins[0][0], split_lists(targets, n, pins, splits)
    check("the shards of tier exec hold each target once, a split target in its shards",
          sorted(t for x in lists for t in x), sorted(whole_targets + shared))
    planted = lambda p, t=whole_targets, f=floors, w=whole: "\n".join(shard_problems(t, shard_lists(t, n, p), p, f, w, []))
    target, rows = next(iter(splits.items()))
    split_red = lambda r: "\n".join(split_problems({target: r}, targets, pins, n))
    check("the real split rows have no problem", split_red(rows), "")
    check("a test that is left out of the split plan is red", f"{target}::{rows[0][1]} is in no shard(s)" in split_red(rows[1:]), True)
    check("a test in two shards is red", "is in 2 shard(s)" in split_red([*rows, (rows[0][0] % n + 1, rows[0][1])]), True)
    check("a split row with no test is red", "which is no test" in split_red([*rows, (1, "gone_test")]), True)
    check("a split row for a shard that ci.yml does not run is red", f"names shard {n + 1}" in split_red([(n + 1, rows[0][1]), *rows[1:]]), True)
    check("the real pins and floors have no problem", planted(pins), "")
    check("a target pinned to a shard that ci.yml does not run is in no shard",
          f"{slow} is in no shard(s)" in planted([(slow, n + 1), *pins[1:]]), True)
    check("a target pinned to two shards is red", f"{slow} is in 2 shard(s)" in planted([*pins, (slow, pins[0][1] % n + 1)]), True)
    check("a pin of a test file that is gone is red", "a pin names gone_run" in planted([*pins, ("gone_run", 1)]), True)
    check("a shard without a floor is red", "do not cover" in planted(pins, f={k: v for k, v in floors.items() if k != n}), True)
    for off in (1, -1):
        check(f"shard floors that miss the floor of the whole tier by {off} are red", "do not cover" in planted(pins, w=whole + off), True)
    with tempfile.TemporaryDirectory() as td:
        for path in cfg.TESTS.glob("*.rs"):
            if path.stem != "array_oob_trap_run":
                (Path(td) / path.name).touch()
        check("the file of a CRITICAL row deleted: the plan is red", [p for p in tier_plan("exec", Path(td))[2] if "CRITICAL" in p],
              ["a CRITICAL, QUARANTINE or ENV_TOLERATED row names array_oob_trap_run, which is no test target of the tier"])
    check("a tolerated target is among the rows that the plan reads", "g2_differential_mlir" in named_targets("exec"), True)
    with tempfile.TemporaryDirectory() as td:
        for name in ("a_new_run.rs", "a_new_folder/main.rs"):
            (Path(td) / name).parent.mkdir(exist_ok=True)
            (Path(td) / name).write_text("#[test]\nfn t() {}\n", encoding="utf-8")
        new = tier_targets("exec", Path(td))
    check("two new test files are targets, each in one shard, with no row", ({"a_new_run", "a_new_folder"} <= set(new), shard_problems(
        new, shard_lists(new, n, []), [], floors, whole, [])), (True, []))
    check("a new test file that no shard holds is red",
          "a_new_run is in no shard(s)" in "\n".join(shard_problems([*whole_targets, "a_new_run"], shard_lists(whole_targets, n, pins), pins, floors, whole, [])), True)
    unit = lambda kind, name, **more: {"kind": [kind], "name": name, "test": True, "doctest": False, **more}
    meta = {"packages": [{"targets": [unit("lib", "l", doctest=True), unit("bin", "b"), unit("test", "t"), unit("bench", "x", test=False),
                                      unit("test", "off", **{"required-features": ["none"]}), unit("example", "e")]}]}
    check("cargo's list keeps an example with tests, which no shard runs, and drops what cargo does not run",
          cargo_targets(meta, set()), ["@bins", "@doc", "@lib", "example:e", "t"])
    _shard_run_cases(check, n, lists)
    apart = {**cfg.feature_deps(), "cross-module-imports": set()}
    check("cross-module-imports without std-surface in Cargo.toml needs a run of its own", run_problems(workflow_jobs(CI)["build_test"], apart),
          ["job build_test: no run of all tests has the features cross-module-imports"])
    check("the real ci.yml has no problem", _ci(), "")
    tier, key, bt = "part: [1, 2, 3, 4, 5, 6, 7]", "part: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]\n", "part: [1, 2, 3, 4]\n"
    for name, edits, want in (
            ("part 7 of the tier job lost (tiers lowering and pkg)", [(tier, "part: [1, 2, 3, 4, 5, 6]")], "Tier 'lowering'"),
            ("shard 6 of the tier job lost", [(tier, "part: [1, 2, 3, 4, 5, 7]")], "without a gap"),
            ("parts 6 to 11 of the self-host job lost", [(key, "part: [1, 2, 3, 4, 5]\n")], "value-shape gate (native_lane_value_shapes_smoke.py)' runs in no"),
            ("part 2 of build_test lost", [(bt, "part: [1]\n")], "std-surface + cross-module-imports together)' runs in no"),
            ("the one run of both features lost", [("--features std-surface,cross-module-imports\n", "--features std-surface\n")],
             "no run of all tests has the features cross-module-imports"),
            ("the one run of both features narrowed to one test", [("--features std-surface,cross-module-imports\n",
             "--features std-surface,cross-module-imports --test cross_module\n")], "no run of all tests has the features std-surface,cross-module"),
            ("the same binaries run again", [("--features std-surface,cross-module-imports\n", "--features std-surface,cross-module-imports\n"
             "          cargo test --locked --no-default-features --features cross-module-imports\n")], "are the same binaries"),
            ("the part axis of build_test lost", [("        " + bt, "")], "build_test: a step reads matrix.part"),
            ("a twelfth part of the self-host job with no step", [(key, "part: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]\n")], "part 12 runs no step"),
            ("a runner lost from the os axis (its include row becomes a job with no part)", [(", windows-2025]", "]")], "include rows"),
            ("the tier call with another N", [("matrix.part }}/6", "matrix.part }}/5")], "/5 in the parts"),
            ("the tier call with a fixed shard", [("--shard ${{ matrix.part }}/6", "--shard 1/6")], "shard 1/6 in the parts"),
            ("the tier step in every part", [("        if: matrix.part != 7\n", "")], "in the parts [1, 2, 3, 4, 5, 6, 7]"),
            ("a part condition with ||", [("if: matrix.part != 7", "if: matrix.part != 7 || true")], "runs in no known part"),
            ("two parts with one check name", [("LLVM ${{ matrix.llvm }}, part ${{ matrix.part }})", "LLVM ${{ matrix.llvm }})")],
             "same check name")):
        check(f"planted fault, {name}: red", want in _ci(*edits), True)


def main(argv: list[str]) -> int:
    if len(argv) not in (3, 4) or argv[0] != "--tier-shard" or not re.fullmatch(r"\d+/\d+", argv[2]) or argv[3:] not in ([], ["--cargo"]):
        print(__doc__, file=sys.stderr)
        return 2
    tier, (k, n) = argv[1], (int(x) for x in argv[2].split("/"))
    lists, floors, wrong = tier_plan(tier)
    if n != len(lists) or not 1 <= k <= n:
        wrong.append(f"shard {k}/{n} is none of the {len(lists)} shard(s) of tier {tier} in {SHARDS.name}")
    if argv[3:]:
        run = start_child(["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"], capture_output=True, text=True, cwd=ROOT)
        cargo = cargo_targets(json.loads(run.stdout), tier_features(tier)) if run.returncode == 0 else []
        wrong += [f"test target {t} is in the list of only one of cargo and {Path(__file__).name}" for t in sorted(set(cargo) ^ set(tier_targets(tier)))]
    if wrong:
        print("\n".join(f"  - {p}" for p in wrong[:20]), file=sys.stderr)
        return 1
    splits = split_table(tier)
    names = [f"{t}=" + ",".join(x for s, x in splits[t] if s == k) if t in splits else t for t in lists[k - 1]]
    print("\n".join([str(floors[k]), *names]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
