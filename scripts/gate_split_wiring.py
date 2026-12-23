#!/usr/bin/env python3
"""Wiring of a gate that ci.yml calls once for each of its sections (R-GATE-BUDGET).

A gate that outgrows its 900 s limit is split, never given more time: ci.yml calls it once for each section
(`--<name>-only`), each call with its own limit. scripts/gate_runner_wiring_lint.py runs `problems` on every
workflow call and `self_test` inside its own --self-test. This part holds the split-gate rules so that the lint
and its contract test stay under their line limits. Six rules, all READ out of the gate's own source:

  groups  each group of the gate runs in exactly one call (GROUPS and FLAGS are literals of the gate);
  derive  `--derive-only` makes the compilers and runs no group, so a call that adds a section flag is refused;
  floors  each `run_gate.py` call of the gate carries `--min-asserted N`, N = the sum of ASSERTED (a literal of
          the gate, the measured verdict count of each group) over the groups of that call, plus `derive`;
  cases   `--list-cases` of the gate prints exactly the rows of testdata/native_cf_cases.tsv (every generated
          case, once): a case dropped from a source, a repeated case or an unpinned case is a problem;
  bypass  the gate reads each source through SOURCES["<key>"] and imports no `*_cases` function itself, so no
          group can run a case list that `--list-cases` does not print.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import ci_parts  # the parts of a job and the shards of a test tier

ROOT = Path(__file__).resolve().parents[1]
GATE = "self_host_native_cf_smoke"
SMOKE = ROOT / "examples" / "mindc_mind" / f"{GATE}.py"
PINNED = ROOT / "examples" / "mindc_mind" / "testdata" / "native_cf_cases.tsv"
LINT = Path(__file__).with_name("gate_runner_wiring_lint.py")
FLAG_RE = re.compile(r"(?<![\w-])--([a-z][a-z0-9-]*)")
FLOOR_RE = re.compile(r"--min-asserted[ =](\d+)")
_FAILURES: list[str] = []


def _literals(smoke: str) -> dict:
    wanted = ("GROUPS", "FLAGS", "ASSERTED")
    return {t.id: ast.literal_eval(a.value) for a in ast.parse(smoke).body if isinstance(a, ast.Assign)
            for t in a.targets if isinstance(t, ast.Name) and t.id in wanted}


def _bypass(smoke: str, keys: set[str]) -> list[str]:
    tree = ast.parse(smoke)
    used = {n.slice.value for n in ast.walk(tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
            and n.value.id == "SOURCES" and isinstance(n.slice, ast.Constant)}
    out = [f"{GATE}: source {k!r} of {PINNED.name} is read through no SOURCES[{k!r}]" for k in sorted(keys - used)]
    out += [f"{GATE}: imports the case source {a.name} itself; read it through SOURCES" for n in ast.walk(tree)
            if isinstance(n, ast.ImportFrom) for a in n.names if a.name.endswith("_cases")]
    return out


def check(calls: list[tuple[str, int, set[str], str]], smoke: str, actual: list[str], want: list[str]) -> list[str]:
    """Every problem of the calls of the gate: (workflow, line, flags given, text before the gate path)."""
    lit = _literals(smoke)
    groups, flags, asserted = lit["GROUPS"], lit["FLAGS"], lit["ASSERTED"]
    out = [f"{GATE}: group {g!r} is run by no section flag" for g in groups if not any(g in gs for gs in flags.values())]
    out += [f"{GATE}: group {g!r} has no verdict count in ASSERTED" for g in ("derive", *groups) if g not in asserted]
    for g in groups:
        runs = [f"{w}:{n}" for w, n, given, _ in calls if "derive-only" not in given
                and (g in {x for f, gs in flags.items() if f in given for x in gs} or not any(f in given for f in flags))]
        if len(runs) != 1:
            out.append(f"{GATE}: group {g!r} runs {len(runs)} time(s) over the calls ({', '.join(runs)}), want 1")
    for w, n, given, head in calls:
        run = {x for f, gs in flags.items() if f in given for x in gs} or (set() if "derive-only" in given else set(groups))
        if "derive-only" in given and any(f in given for f in flags):
            out.append(f"{w}:{n}: --derive-only runs no group, so a section flag in the same call runs nothing")
        if "run_gate.py" not in head:
            continue  # a shell-loop entry of the gate: no floor to read
        floor = FLOOR_RE.search(head)
        need = sum(asserted.get(g, 0) for g in run) + (asserted.get("derive", 0) if "derive-only" in given else 0)
        if not floor or int(floor.group(1)) != need:
            out.append(f"{w}:{n}: the call needs --min-asserted {need}, has {floor.group(1) if floor else 'none'} "
                       "(the sum of ASSERTED over its groups)")
    dup = sorted({r for r in actual if actual.count(r) > 1})
    out += [f"{GATE}: case {r!r} is listed twice by --list-cases" for r in dup]
    out += [f"{GATE}: case {r!r} of {PINNED.name} is not run by any source (dropped)" for r in want if r not in actual]
    out += [f"{GATE}: case {r!r} is run by a source but is not pinned in {PINNED.name}" for r in actual if r not in want]
    return out + _bypass(smoke, {r.split("\t")[0] for r in want})


def _calls(workflows: list[Path], segments) -> list[tuple[str, int, set[str], str]]:
    out = []
    for wf in workflows:
        for n, seg in segments(wf):
            head, found, tail = seg.partition(GATE)
            if found and not re.match(r"\w", tail):
                out.append((wf.name, n, set(FLAG_RE.findall(tail)), head))
    return out


def _rows(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln and not ln.startswith("#")]


def _arg(argv: list[str], name: str, default: Path) -> Path:
    return Path(argv[argv.index(name) + 1]) if name in argv else default


def problems(workflows: list[Path], argv: list[str], segments) -> list[str]:
    """The lint entry. `segments(workflow)` yields (line, shell segment) of its run blocks; options of the lint
    --smoke, --cases-actual and --cases-want replace the real files (the self-test drives them)."""
    calls, parts = _calls(workflows, segments), ci_parts.problems(workflows)
    if not calls:
        return parts  # not wired in these workflows: SMOKE_WIRING.tsv and smoke_wiring_lint.py govern that
    smoke = _arg(argv, "--smoke", SMOKE)
    if "--cases-actual" in argv:
        actual = _rows(_arg(argv, "--cases-actual", SMOKE).read_text(encoding="utf-8"))
    else:
        run = subprocess.run([sys.executable, str(smoke), "--list-cases"], capture_output=True, text=True, cwd=ROOT)
        if run.returncode != 0:
            return [f"{GATE} --list-cases exited {run.returncode}: {run.stderr.strip()[-200:]}"]
        actual = _rows(run.stdout)
    out = check(calls, smoke.read_text(encoding="utf-8"), actual,
                _rows(_arg(argv, "--cases-want", PINNED).read_text(encoding="utf-8")))
    if not out:
        print(f"[PASS] {GATE}: {len(calls)} call(s) run each group once, each floor is its measured count, "
              f"{len(actual)} cases pinned")
    return out + parts


# ---- self-test: every rule has a red control; the real tree is the green one ----

def _check(name: str, got: object, want: object) -> None:
    if got == want:
        print(f"[PASS] {name}")
    else:
        _FAILURES.append(name)
        print(f"[FAIL] {name}\n       got  {got!r}\n       want {want!r}")


_SMK = ("GROUPS = ('a', 'b', 'c')\nFLAGS = {'a-only': ('a',), 'bc-only': ('b', 'c')}\n"
        "ASSERTED = {'derive': 2, 'a': 1, 'b': 3, 'c': 5}\n"
        "from x import dense\nSOURCES['a']\nSOURCES['b']\n")
_ROWS = ["a\tone", "b\ttwo", "b\tthree"]
RUN = "python3 scripts/run_gate.py "


def _c(*specs: tuple[str, int]) -> list:
    """Calls from (text after the gate name, floor): the floor 0 writes no --min-asserted."""
    return [("ci.yml", 10 + i, set(FLAG_RE.findall(t)), RUN + (f"--min-asserted {f} " if f else "") + "x/")
            for i, (t, f) in enumerate(specs)]


def _probs(calls, smoke: str = _SMK, actual=_ROWS, want=_ROWS) -> list[str]:
    return check(calls, smoke, actual, want)


def _has(probs: list[str], *texts: str) -> bool:
    return all(any(t in p for p in probs) for t in texts)


def _real_lint(*extra: str) -> tuple[int, str]:
    """Drive the real lint on the real workflows, with the given option overrides."""
    p = subprocess.run([sys.executable, str(LINT), *extra], capture_output=True, text=True, cwd=ROOT)
    return p.returncode, p.stdout + p.stderr


def _smoke_cases(plant: str = "") -> str:
    """`--list-cases` of the real gate; `plant` is Python run first, in the gate's own modules."""
    code = f"import sys; sys.path.insert(0, 'examples/mindc_mind'); import _cf_harness as H\n{plant}\nprint('\\n'.join(H.case_rows()))"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    return p.stdout if p.returncode == 0 else p.stderr


def case_groups_run_once() -> None:
    ok = _probs(_c(("--derive-only /t", 2), ("--a-only", 1), ("--bc-only", 8)))
    _check("sections that cover each group once, with their floors, pass", ok, [])
    _check("one call without a flag runs every group and needs their floors", _probs(_c(("", 9))), [])
    p = _probs(_c(("--derive-only /t", 2), ("--a-only", 1)))
    _check("a dropped section names the groups it dropped", _has(p, "group 'b' runs 0", "group 'c' runs 0"), True)
    _check("a group run twice fails", _has(_probs(_c(("--a-only", 1), ("--bc-only", 8), ("--a-only", 1))), "group 'a' runs 2"), True)
    p = _probs(_c(("", 9)), _SMK.replace("GROUPS = ('a', 'b', 'c')", "GROUPS = ('a', 'b', 'c', 'd')"))
    _check("a group that no section flag runs fails", _has(p, "group 'd' is run by no section flag"), True)


def case_derive_only_takes_no_section_flag() -> None:
    """The planted call of the confirm: --derive-only beside --flat-only, with the --flat-only call removed."""
    p = _probs(_c(("--derive-only /t --bc-only", 10), ("--a-only", 1)))
    _check("--derive-only with a section flag fails", _has(p, "--derive-only runs no group"), True)
    _check("the group that its call only seemed to run is reported", _has(p, "group 'b' runs 0"), True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CF_")}
    run = subprocess.run([sys.executable, str(SMOKE), "--derive-only", tempfile.gettempdir(), "--flat-only"],
                         capture_output=True, text=True, env=env)
    _check("the gate itself exits 2 on that call", (run.returncode, "cannot be combined" in run.stderr), (2, True))


def case_floors_are_the_measured_counts() -> None:
    lows = _probs(_c(("--derive-only /t", 2), ("--a-only", 1), ("--bc-only", 7)))
    _check("a floor below the measured count fails", _has(lows, "needs --min-asserted 8, has 7"), True)
    _check("a call with no floor fails", _has(_probs(_c(("--derive-only /t", 0), ("--a-only", 1), ("--bc-only", 8))),
                                               "needs --min-asserted 2, has none"), True)
    loop = [("ci.yml", 5, set(), "            ")]
    _check("a shell-loop entry of the gate reads no floor", _probs(loop), [])


def case_a_dropped_case_is_red() -> None:
    _check("a pinned case no source runs fails", _has(_probs(_c(("", 9)), actual=_ROWS[:2]), "'b\\tthree' of"), True)
    _check("a case that no row pins fails", _has(_probs(_c(("", 9)), want=_ROWS[:2]), "'b\\tthree' is run by a source"), True)
    _check("a case listed twice fails", _has(_probs(_c(("", 9)), actual=_ROWS + _ROWS[:1]), "'a\\tone' is listed twice"), True)
    _check("a source read through no SOURCES entry fails",
           _has(_probs(_c(("", 9)), _SMK.replace("SOURCES['b']\n", "")), "source 'b' of"), True)
    _check("a case function imported by the gate fails",
           _has(_probs(_c(("", 9)), _SMK + "from _cf_giant import extreme_cases\n"), "imports the case source extreme_cases"), True)


def case_real_gate_is_pinned_and_a_planted_drop_is_red() -> None:
    real = _smoke_cases()
    _check("--list-cases of the gate prints the pinned rows", _rows(real), _rows(PINNED.read_text(encoding="utf-8")))
    plants = (("`dense_cases() + extreme_cases()` -> `dense_cases()`", "H.SOURCES['bounded'] = H.dense_cases"),
              ("the last of the 6 sized default programs", "H.SOURCES['capdefault.programs'] = lambda: H.default_programs()[:-1]"))
    for what, plant in plants:
        dropped = _smoke_cases(plant)
        with tempfile.NamedTemporaryFile("w", suffix=".tsv") as f:
            f.write(dropped)
            f.flush()
            rc, out = _real_lint("--cases-actual", f.name)
        _check(f"the planted drop ({what}) removes a case", len(_rows(dropped)) < len(_rows(real)), True)
        _check(f"the real lint with that drop exits 1 and names the dropped case",
               (rc, "of native_cf_cases.tsv is not run by any source (dropped)" in out), (1, True))
    _check("the real lint without a plant exits 0", _real_lint()[0], 0)


# The plants of R4 and R10 in ONE python3 process. It starts no compiler and no git: the two derivations and the
# tree id are stubs, so each verdict of `--derive-only` and each refusal of check_manifest is judged on planted files.
_BIND = r"""
import pathlib, sys, tempfile
sys.path.insert(0, 'examples/mindc_mind')
import _cf_harness as H
import self_host_native_cf_smoke as G

def show(key, value):
    print(f'BIND {key}={value}')

def put(path, body):
    path.write_bytes(body)
    return path

def derive(bounded_body, bind=H.write_manifest):
    G.derive_stage1 = lambda td: put(td / 'stage1.elf', b'\x7fELF one')
    G.derive_stage1_bounded = lambda td: put(td / 'stage1_bounded.elf', bounded_body)
    G.write_manifest = bind
    with tempfile.TemporaryDirectory() as out:
        sys.argv = ['gate', '--derive-only', out]
        return G.main()

d = pathlib.Path(sys.argv[1])
elf, bounded = put(d / 'stage1.elf', b'\x7fELF one'), put(d / 'stage1_bounded.elf', b'\x7fELF two')
show('elf_ok', [H.elf_ok(f) for f in (elf, d / 'absent.elf', put(d / 'empty.elf', b''), put(d / 'text.elf', b'no ELF'))])
H._tree_id = lambda: '1' * 40
H.write_manifest(d)
show('pair', [H.check_manifest(elf), H.check_manifest(bounded)])
H._tree_id = lambda: '2' * 40
show('other_tree', H.check_manifest(elf))
H._tree_id = lambda: 'none'
show('no_tree', H.check_manifest(elf))
H._tree_id = lambda: '1' * 40
show('derive_good', derive(b'\x7fELF two'))
show('derive_no_elf', derive(b'no ELF'))
show('derive_unbound', derive(b'\x7fELF two', bind=lambda td: None))
put(bounded, b'\x7fELF stale')
show('stale', H.check_manifest(bounded))
put(d / H.MANIFEST, (d / H.MANIFEST).read_bytes().replace(b'source ', b'source 0'))
show('source', H.check_manifest(elf))
"""


def case_stage1_files_are_bound_to_the_tree() -> None:
    """R4 and R10: the verdict of --derive-only reads the file, and a stale or foreign compiler is refused with rc 2."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("CF_")} | {"MINDC_BIN": sys.executable}
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, "-c", _BIND, d], capture_output=True, text=True, cwd=ROOT, env=env)
        run = subprocess.run([sys.executable, str(SMOKE), "--bounded-only", "--stage1-bounded", f"{d}/stage1_bounded.elf"],
                             capture_output=True, text=True, env=env)
    got = dict(ln[5:].split("=", 1) for ln in p.stdout.splitlines() if ln.startswith("BIND ") and "=" in ln)
    _check("elf_ok passes an ELF file and fails an absent, an empty and a text file", got.get("elf_ok"), "[True, False, False, False]")
    _check("a derived pair passes its manifest", got.get("pair"), "[None, None]")
    _check("a manifest of another git tree is refused", "derived on git tree " + "1" * 40 in got.get("other_tree", ""), True)
    _check("with no git tree the source row binds the file", got.get("no_tree"), "None")
    _check("--derive-only passes two bound ELF files", got.get("derive_good"), "0")
    _check("--derive-only fails a derived file that is no ELF", got.get("derive_no_elf"), "1")
    _check("--derive-only fails a derived file that no manifest binds", got.get("derive_unbound"), "1")
    _check("a planted stale bounded file is refused", "not the file --derive-only wrote" in got.get("stale", ""), True)
    _check("a manifest of another source is refused", "another compiler source" in got.get("source", ""), True)
    _check("the gate exits 2 on the stale file before it runs a case", (run.returncode, "BLOCKED" in run.stdout), (2, True))


def self_test() -> list[str]:
    for fn in sorted((v for k, v in globals().items() if k.startswith("case_") and callable(v)), key=lambda f: f.__name__):
        fn()
    ci_parts.self_test(_check)
    return _FAILURES
