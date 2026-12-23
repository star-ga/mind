"""Floor cases of the gate-assert count contract.

A gate whose green run states its own verdict count (the legs of the mic@3 flip
gate, the `VERDICTS` of a gate source) must be called with exactly that count as
its runner floor. tests/gate_assert_count_contract_test.py runs both cases with
its `check`; the runners it starts are the two time limit cases below.
"""
from __future__ import annotations

import ast
import contextlib
import io
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable
from unittest import mock

import self_host_bounded_profile_smoke as bounded  # on sys.path, as the next one
import smoke_wiring_lint  # on sys.path: the contract test puts examples/mindc_mind there first

REPO = Path(__file__).resolve().parent.parent
Check = Callable[[str, object, object], None]


def case_flip_gate_floor_counts_every_leg(check: Check) -> None:
    """The whole-module mic@3 FLIP gate prints one verdict per leg on a green
    run (the flip, the record-binding rows, the refusal pins). Its runner call
    sites carry a measured floor, so each must demand every leg, or a dropped
    leg grades green. The leg count is READ from the gate source (one literal
    `PASS:` print per leg), so a leg added without a floor change turns this red."""
    gate = REPO / "examples" / "mindc_mind" / "mic3_flip_smoke.py"
    legs = 0
    for node in ast.walk(ast.parse(gate.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print" and node.args):
            continue
        arg = node.args[0]
        head = arg.values[0] if isinstance(arg, ast.JoinedStr) and arg.values else arg
        if isinstance(head, ast.Constant) and str(head.value).startswith("PASS:"):
            legs += 1
    check("flip gate: legs read from the gate source", legs >= 3, True)
    checked = 0
    for rel in (".github/workflows/ci.yml", "scripts/preflight.sh"):
        joined = (REPO / rel).read_text(encoding="utf-8").replace("\\\n", " ")
        for line in joined.splitlines():
            if "run_gate.py" not in line or "mic3_flip_smoke" not in line:
                continue
            checked += 1
            m = smoke_wiring_lint.MIN_ASSERTED_RE.search(line)
            check(f"{rel}: flip gate floor is its leg count", int(m.group(1)) if m else 1, legs)
    check("flip-gate call sites found", checked >= 2, True)


def _declared_verdicts(gate: Path) -> int | None:
    """The module-level `VERDICTS` of a gate source: the number of verdict lines
    of its green run, as a sum of its own row-table constants. None if absent."""
    consts: dict[str, int] = {}

    def value(node: ast.expr) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name):
            return consts[node.id]
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return value(node.left) + value(node.right)
        raise ValueError(ast.dump(node))

    for node in ast.parse(gate.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                consts[node.targets[0].id] = value(node.value)
            except (KeyError, ValueError):
                pass
    return consts.get("VERDICTS")


def case_declared_verdict_count_is_the_call_site_floor(check: Check) -> None:
    """A gate that declares `VERDICTS` (its rows count themselves at run time)
    states its own green count, so every runner call site of it must demand that
    number: a floor below it lets a dropped row grade green. The call sites are
    READ out of the wiring files, the count out of the gate source."""
    seen: dict[str, int] = {}
    for rel in (".github/workflows/ci.yml", "scripts/preflight.sh"):
        joined = (REPO / rel).read_text(encoding="utf-8").replace("\\\n", " ")
        for line in joined.splitlines():
            if "run_gate.py" not in line:
                continue
            tail = line.split("run_gate.py", 1)[1].split()
            gate = next((t for t in tail if t.endswith((".py", ".sh")) and not t.startswith("-")), "")
            if not gate.endswith(".py") or not (REPO / gate).is_file():
                continue
            want = _declared_verdicts(REPO / gate)
            if want is None:
                continue
            seen[gate] = seen.get(gate, 0) + 1
            m = smoke_wiring_lint.MIN_ASSERTED_RE.search(line)
            check(f"{rel}: {gate} floor is its declared VERDICTS", int(m.group(1)) if m else 1, want)
    diag = "examples/mindc_mind/self_host_native_diag_smoke.py"
    check("diag smoke declares its verdict count", _declared_verdicts(REPO / diag) is not None, True)
    check("diag smoke call sites found", seen.get(diag, 0) >= 1, True)


def case_runner_prints_what_a_gate_stopped_at_its_limit_had_written(check: Check) -> None:
    """R-GATE-BUDGET: a gate that wrote 2 case lines (unflushed, so block-buffered in a pipe) and then outlives
    --timeout 2 is killed. The runner prints both lines, then `run_gate: TIME <gate> secs=<n> limit=2`, then FAIL.
    Before this the output of a timed-out gate was dropped (0 of 2 lines); the mutation that brings it back is
    removing `-u` from the child command or the echo in the timeout branch of run_one."""
    with tempfile.TemporaryDirectory() as td:
        gate = Path(td) / "slow_gate.py"
        gate.write_text('import time\nprint("[PASS] case one")\nprint("[PASS] case two")\ntime.sleep(60)\n', encoding="utf-8")
        proc = subprocess.run([sys.executable, str(REPO / "scripts" / "run_gate.py"), "--timeout", "2", str(gate)],
                              capture_output=True, text=True, cwd=str(REPO), timeout=120)
    lines = (proc.stdout + proc.stderr).splitlines()
    check("runner reports the timeout (rc)", proc.returncode, 124)
    check("runner prints both case lines of the stopped gate", [ln for ln in lines if ln.startswith("[PASS] case")],
          ["[PASS] case one", "[PASS] case two"])
    times = [i for i, ln in enumerate(lines) if re.fullmatch(r"run_gate: TIME \S+ secs=\d+ limit=2", ln)]
    fails = [i for i, ln in enumerate(lines) if ln.startswith("run_gate: FAIL") and "timed out after 2s" in ln]
    check("one TIME line comes before the FAIL line", (len(times), len(fails), times < fails), (1, 1, True))


def case_a_time_limit_is_no_proof_in_the_vacuity_sweep(check: Check) -> None:
    """The sweep requires every compiler-dependent gate to be REJECTED with the compiler gone. A gate stopped at the
    time limit decided nothing: under load, or with a compiler it still reached, it was counted as rejected and the
    sweep was green by chance. Each leg must be red and name the gate, also when only one of its CI argvs is stopped.
    The planted gates take the handle name from the runner, so this file names none."""
    sys.path.insert(0, str(REPO / "scripts"))
    import run_gate

    handle = run_gate.ENV_POINTED_HANDLES[0]
    head = f"import os, sys, time\nhandle = os.environ.get({handle!r})\n"
    planted = {"rejects.py": "sys.exit(1)\n",
               "slow_when_absent.py": "time.sleep(60 if handle else 0)\nsys.exit(1)\n",
               "slow_when_unset.py": "time.sleep(0 if handle else 60)\nsys.exit(1)\n",
               "slow_first_argv.py": "time.sleep(60 if sys.argv[1:] == ['slow'] else 0)\nsys.exit(1)\n"}

    def swept(*gates: str) -> tuple[int, list[str], bool]:
        """Exit code, the gates that a FAIL line calls not proven, and whether the second leg ran."""
        out = io.StringIO()
        with mock.patch.multiple(run_gate, ROOT=root, corpus=lambda: list(gates),
                                 _CI_ARGVS={"slow_first_argv.py": [["slow"], []]}), contextlib.redirect_stdout(out):
            rc = run_gate.sweep(True, 4, 5)
        text = out.getvalue()
        return rc, sorted(re.findall(r"^FAIL  (\S+): not proven: timed out after 5s", text, re.M)), "unset-handle leg: gates=" in text

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "scripts").mkdir()
        shutil.copy(REPO / "scripts" / "gate_assert.py", root / "scripts")
        for name, body in planted.items():
            (root / name).write_text(head + body, encoding="utf-8")
        check("sweep: gates that reject in both legs are proven", swept("rejects.py"), (0, [], True))
        check("sweep: a time limit with the handles absent is red and named, also behind a later argv",
              swept("rejects.py", "slow_when_absent.py", "slow_first_argv.py"), (1, ["slow_first_argv.py", "slow_when_absent.py"], False))
        check("sweep: a time limit with the handles unset is red and named",
              swept("rejects.py", "slow_when_unset.py"), (1, ["slow_when_unset.py"], True))


def case_the_oom_check_reads_its_own_cgroup(check: Check) -> None:
    """The bounded-profile gate compared `oom_kill` of /proc/vmstat before and after. That counter is of the whole host:
    in a container a kill of another tenant turned the gate red, and without the counter -1 == -1 was a PASS. It reads
    memory.events of the cgroup the kernel charges it to (the nearest one with the file), and without one it is red as
    not proven."""
    with tempfile.TemporaryDirectory() as td:
        mount, proc = Path(td) / "cgroup", Path(td) / "self"
        job = mount / "system.slice" / "job.service"
        job.mkdir(parents=True)

        def kills(line: str) -> object:
            proc.write_text(line, encoding="utf-8")
            return bounded.oom_kills(proc, mount)

        check("oom: no memory.events anywhere", kills("0::/system.slice/job.service\n"), None)
        (mount / "system.slice" / "memory.events").write_text("oom 9\noom_kill 7\noom_group_kill 8\n", encoding="utf-8")
        check("oom: the nearest cgroup that has the file", kills("0::/system.slice/job.service\n"), 7)
        (job / "memory.events").write_text("oom 0\noom_kill 2\n", encoding="utf-8")
        check("oom: the own cgroup first, beside a v1 row", kills("4:memory:/x\n0::/system.slice/job.service\n"), 2)
        check("oom: a cgroup outside the namespace is not ours", kills("0::/../system.slice\n"), None)
        check("oom: cgroup v1 only", kills("4:memory:/x\n"), None)
        (mount / "memory.events").write_text("oom_kill many\n", encoding="utf-8")
        check("oom: a count that is no number", kills("0::/\n"), None)
        check("oom: no /proc/self/cgroup", bounded.oom_kills(Path(td) / "none", mount), None)
    check("oom: verdict", [bounded.oom_verdict(*pair)[0] for pair in ((3, 3), (3, 4), (None, 3), (3, None), (None, None))],
          [True, False, False, False, False])
    check("oom: what can not be read is not proven", bounded.oom_verdict(None, None)[1].startswith("not proven: "), True)


CASES = (case_flip_gate_floor_counts_every_leg, case_declared_verdict_count_is_the_call_site_floor,
         case_runner_prints_what_a_gate_stopped_at_its_limit_had_written,
         case_a_time_limit_is_no_proof_in_the_vacuity_sweep, case_the_oom_check_reads_its_own_cgroup)
