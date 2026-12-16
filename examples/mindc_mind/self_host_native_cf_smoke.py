#!/usr/bin/env python3
"""Native stage1: general control flow (HOME lowering) — three-way behavioural gate.

What it proves
--------------
The stage1 compiler built from THIS tree's main.mind compiles arbitrary nesting
of if / else / else-if / while / break / continue / return and value-if, with
`&&` / `||` / `!` short-circuit, in functions with and without parameters, and
the programs it emits behave exactly like the MLIR backend and like an
independent Python interpreter of the same program (exit status AND stdout).

Before this change stage1 refused every such program (rc 3): its PT_NOTE is the
IR trace hash, computed by the pure-MIND mic@3 twin, and the twin covers fewer
function shapes than the native emitter. selftest_native_elf_stage now keeps
the IR-hash note when the twin can compute it and otherwise lowers exactly the
functions the twin rejected on the HOME path (main.mind: "HOME-SLOT LOWERING"),
marking the note as a SOURCE note (n_type 2). See the census rules A1 A6 A7 A9
L1 L2 L3 O1 O2 O3 in the fixtures.

Legs (each a separate, non-shared implementation):
  native  stage1 ELF derived from this tree (frozen seed -> tree source), fed
          the program through the stdin image protocol, then run.
  MLIR    `mindc build --backend mlir` of the same program, then run.
  Python  _cf_corpus.Interp over the generator's own AST (corpus), or the
          hand-derived `// expect:` header (fixtures).

Steps
  0. harness   the gate's own exec helpers (run_bin, the bounded run) survive
               ETXTBSY: exec of an ELF while another process holds a write
               descriptor on it (deterministic), and 600 pooled write+exec cases
               with forking siblings (the thread-pool race). Every exec goes
               through exec_run, which retries ETXTBSY for up to 5 s.
               `--harness-only` runs just this step.
  1. fixtures  testdata/native_cf/*.mind. Header keys:
               `// expect: exit=N`, `// stdout: TEXT` (hand-derived),
               `// note: 1|2` (required PT_NOTE n_type),
               `// mlir: nobuild` (pinned MLIR limitation: must not build),
               `// mlir: nobuild=TEXT` (pinned MLIR build failure whose
               error tail contains TEXT),
               `// mlir: exit=N` (pinned MLIR defect: MLIR must give N).
  2. corpus    deterministic random programs (default seeds 11,12 x 160 = 320,
               fed unseeded: they call no std function);
               native == Python == MLIR. An MLIR build failure is accepted only
               for the pinned "break/continue outside a loop" limitation.
               A second, "shadow" profile (default seed 13 x 80) lets half of
               the new bindings re-use a visible name, so lets shadow outer
               variables and parameters inside loop bodies, if branches and
               value-if branches; native == Python strictly, and MLIR may
               differ only where a loop body re-binds a name (pinned:
               mlir_shadow_exit_carry.mind).
  3. capacity  census X1, every case success (== Python) or a clean rc-3
               refusal with a diagnostic and no ELF; never a signal, never the
               arena trap (exit 70); generators in _cf_giant.py. Default
               profile: a 2500-arm else-if chain in a loop, 800/2800-statement
               let/if-return functions, 520/300/600 reassignments past the SSA
               let-env. Bounded production profile (the frozen seed + v2 header:
               768 MiB arena, 384 MiB stack; RLIMIT_AS 2 GiB like the downstream
               consumer harness): dense if/else trees (2048 leaves, 1024 + 2600
               comment lines); giant FLAT statement lists in every statement
               position (body, then, else, while, value-if, calls, if sequence,
               chained / shadowing lets, let/assign pairs, three-term `&&` and
               `||` conditions) at a mid size and at the token-budget boundary,
               under RLIMIT_CPU (`--flat-only`); DEEP trees (40000-term chains,
               parentheses, calls, `as`, unary minus, `&&` conditions, nested
               ifs / value-ifs / loops; `--deep-only`), also through the bounded
               compiler fed a v1 image and the default compiler; whole-program
               CAPACITY (`--capacity-only`): 8100 small functions and 10000 x
               100-let functions (27 MB), whose SSA tables / token stream ran
               the arena out (exit 70); a 1 MB string literal and 4 MB
               identifier, digit run and comment line (the lexer walked a token
               one stack frame per byte: SIGSEGV); a balanced 65536-leaf `+`
               tree in one expression (the mic@3 descriptor walk took a frame per
               node: SIGSEGV); smaller twins of each must compile. Whole-program
               extremes (a 65536-leaf 18.8 MB tree, a 21 MB refused program, a
               1.96 MB unseeded tree) in both profiles and with the unseeded
               image.
  4. refusal   a HOME-lowered function that takes an address refuses cleanly
               (rc 3, no ELF), never a crash.
  5. twin      with MINDC_SO set, the oracle .so's selftest_native_elf_stage
               emits the SAME bytes as stage1 for every fixture.
  6. oracle    (_cf_oracle.py; `--oracle-only`) every __mind_free in main.mind
               frees a __mind_alloc result; with MINDC_SO, the .so runs every
               fixture and a corpus slice, and emits this tree's own combined
               source (the self-host loop's oracle leg), under glibc's free
               checking (glibc.malloc.check=3): the self-emit must equal stage1.
               A free of an nb_ntab table's interior pointer aborted the .so on
               its own source ("double free or corruption") while every
               native gate stayed green (the arena ignores frees).

Usage:
  MINDC_BIN=target/release/mindc [MINDC_SO=/tmp/oracle.so] \\
    python3 self_host_native_cf_smoke.py [--stage1 PATH] [--stage1-bounded PATH] [--seeds 11,12]
Without --stage1 / --stage1-bounded each compiler is derived from the frozen seed
and this tree (two whole self-compiles, in parallel).
Sections (R-GATE-BUDGET: each call of ci.yml uses at most half of its 900 s limit): --derive-only DIR makes
both compilers once; each call of a section flag (FLAGS below) then takes them from --stage1 and
--stage1-bounded. No section flag runs every group. Each group is in exactly one flag, and
scripts/gate_split_wiring.py (run by the wiring lint) proves that the calls of ci.yml run each group once, each
with --min-asserted = the sum of ASSERTED of its groups, and that --list-cases prints exactly the rows of
testdata/native_cf_cases.tsv (regenerate it, with its 3 comment lines, in the commit that ADDS a case).
--derive-only DIR also writes DIR/stage1.manifest (git tree id, sha256 of the compiled source and of both ELF
files); a section call that takes --stage1 / --stage1-bounded exits 2 when its file does not match.
Exit: 0 ALL PASS, 1 FAIL, 2 BLOCKED (no MLIR-capable mindc / no seed).
"""

import argparse
import ctypes
import os
import pathlib
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

_HERE = pathlib.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
import _cf_corpus as C  # noqa: E402
import _cf_oracle as O  # noqa: E402
from _selfhost_sources import compiler_library  # noqa: E402
from _cf_giant import (  # noqa: E402
    FLAT_CPU,
    REFUSE_ADDR,
    scaling_checks,
)

from _cf_harness import (  # noqa: E402
    BLOB,
    CAP_CPU,
    CORPUS,
    FIXTURES,
    MLIR_LIMIT,
    SEED,
    SOURCES,
    STD_MODULES,
    Report,
    _etxtbsy_retries,
    capped,
    check_manifest,
    derive_stage1,
    derive_stage1_bounded,
    elf_ok,
    exec_run,
    header,
    image,
    case_rows,
    mlir,
    native,
    native_bounded,
    nice,
    run_bin,
    std_blob,
    v2_header,
    write_manifest,
)


def check_fixture(f: pathlib.Path, stage1, mindc, so):
    src = f.read_text()
    want = (int(header(src, "expect").split("=")[1]), header(src, "stdout").encode())
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        got, elf = native(stage1, src.encode(), td)
        mres = mlir(mindc, src, td)
    tag = f.name
    if got != want:
        return False, f"fixture {tag}: native={got} want={want}"
    note = header(src, "note")
    if note is not None and elf[-44] != int(note):
        return False, f"fixture {tag}: PT_NOTE n_type={elf[-44]} want {note}"
    mspec = header(src, "mlir")
    if mspec is not None and mspec.startswith("nobuild"):
        why = mspec[len("nobuild="):] if mspec.startswith("nobuild=") else MLIR_LIMIT
        if mres[0] != "nobuild" or why not in mres[1]:
            return False, f"fixture {tag}: pinned MLIR build failure ({why!r}) changed: mlir={mres}"
        mtxt = f"MLIR refuses to build (pinned: {why!r})"
    elif mspec is not None:
        pinned = int(mspec.split("=")[1])
        if mres[0] != pinned:
            return False, f"fixture {tag}: pinned MLIR defect changed: mlir={mres} pinned exit={pinned}"
        mtxt = f"MLIR exit={pinned} (pinned MLIR defect)"
    else:
        if mres != want:
            return False, f"fixture {tag}: mlir={mres} want={want}"
        mtxt = "== MLIR"
    if so is not None:
        so_elf = so_stage(so, src.encode())
        if so_elf != elf:
            return False, f"fixture {tag}: oracle .so stage bytes ({len(so_elf)}B) != stage1 bytes ({len(elf)}B)"
        mtxt += " ; .so == stage1 bytes"
    return True, f"fixture {tag}: exit={want[0]} stdout={want[1].decode()!r} native == hand-derived {mtxt}"


def so_stage(so, src: bytes) -> bytes:
    """One independent oracle request per process; preserve the byte comparison."""
    with tempfile.TemporaryDirectory() as tdn:
        out = pathlib.Path(tdn) / "stage.elf"
        out.with_suffix(".mind").write_bytes(src)
        ok, why = O.run_checked_child(pathlib.Path(__file__), "stage-file", str(so), out)
        if not ok:
            raise RuntimeError(f"oracle stage failed: {why}")
        return out.read_bytes()


def tiny_elf(code: int) -> bytes:
    """A 132-byte static x86-64 ELF that exits with `code` (harness self-check payload)."""
    base, off = 0x400000, 64 + 56
    text = b"\xbf" + struct.pack("<i", code) + b"\xb8\x3c\x00\x00\x00\x0f\x05"  # mov edi; mov eax,60; syscall
    size = off + len(text)
    eh = struct.pack("<16sHHIQQQIHHHHHH", b"\x7fELF\x02\x01\x01" + bytes(9), 2, 0x3E, 1, base + off,
                     64, 0, 0, 64, 56, 1, 0, 0, 0)
    ph = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, size, size, 0x1000)
    return eh + ph + text


def write_elf(path: pathlib.Path, elf: bytes) -> pathlib.Path:
    path.write_bytes(elf)
    path.chmod(0o755)
    return path


def harness_checks(rep: Report, jobs: int, td: pathlib.Path) -> None:
    """The gate writes ELFs and execs them from a thread pool. Any process that
    holds a write descriptor on a file makes exec of that file fail with ETXTBSY
    (Text file busy); a sibling thread's fork (subprocess with preexec_fn) holds
    copies of every descriptor open at fork time until its child execs. Both
    checks drive the gate's own helpers (run_bin, native_bounded's run)."""
    print("[cf] harness: refusal requires rc 3, a diagnostic, and empty stdout")
    for label, output, diagnostic, accepted in (
        ("clean", "", "printf 'capacity refusal\\n' >&2", True),
        ("silent", "", "", False),
        ("whitespace", "", "printf ' \\n' >&2", False),
        ("elf", "printf '\\177ELFjunkjunk'", "printf 'refused\\n' >&2", False),
        ("text", "printf 'unexpected output'", "printf 'refused\\n' >&2", False),
    ):
        stub = td / f"refusal-{label}.sh"
        stub.write_text(f"#!/bin/sh\ncat >/dev/null\n{output}\n{diagnostic}\nexit 3\n")
        stub.chmod(0o755)
        src = b"fn main() -> i64 { 0 }"
        default, _ = native(stub, src, td)
        bounded = native_bounded(stub, src, td)
        for profile, got in (("default", default), ("bounded", bounded)):
            rep.check((got[:2] == ("refused", 3)) == accepted,
                      f"harness {profile} {label} refusal: {got[:2]}, accepted={accepted}")
    print("[cf] harness: exec of a freshly written ELF while a writer holds it (ETXTBSY)")
    h = write_elf(td / "held.elf", tiny_elf(7))
    for label, kw in (("run_bin", {}), ("bounded run", {"timeout": 120, "preexec_fn": capped})):
        holder = subprocess.Popen([sys.executable, "-c", "import sys, time; f = open(sys.argv[1], 'r+b'); "
                                   "print('held', flush=True); time.sleep(0.4)", str(h)],
                                  stdout=subprocess.PIPE)
        held = holder.stdout.readline().strip() == b"held"
        try:
            got = run_bin(h, **kw)
        except OSError as e:
            got = ("OSError", e.errno, e.strerror)
        holder.wait()
        rep.check(held and got == (7, b""), f"harness {label}: exec while another process holds a write "
                                            f"descriptor (writer released after 0.4 s): got={got} want=(7, b'')")
    sib = write_elf(td / "sibling.elf", tiny_elf(0))
    n = 600

    def case(k: int):
        with tempfile.TemporaryDirectory() as cdn:
            exec_run([str(sib)], capture_output=True, preexec_fn=nice)  # a sibling fork, like native_compile
            p = write_elf(pathlib.Path(cdn) / "n.elf", tiny_elf(k % 200))  # like native(): write the ELF
            try:
                got = run_bin(p)  # then exec it
            except OSError as e:
                got = ("OSError", e.errno)
            exec_run([str(sib)], capture_output=True, preexec_fn=nice)  # like mlir()
        return got == (k % 200, b""), got

    before = _etxtbsy_retries[0]
    with ThreadPoolExecutor(max(4, jobs)) as ex:
        res = list(ex.map(case, range(n)))
    bad = [g for ok, g in res if not ok]
    rep.check(not bad, f"harness pooled write+exec ({n} cases, {max(4, jobs)} threads, forking siblings): "
                       f"{len(bad)} failed{(' e.g. ' + str(bad[:3])) if bad else ''}")
    print(f"  ETXTBSY retries absorbed: {_etxtbsy_retries[0]} ({_etxtbsy_retries[0] - before} in the pool)")


def corpus_case(args):
    name, src, exp, ba, stage1, mindc = args
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        got, _ = native(stage1, src.encode(), td, seeded=False)
        mres = mlir(mindc, src, td)
    return name, src, exp, ba, got, mres


def parallel_bounded(rep: Report, stage1b: pathlib.Path, td: pathlib.Path, jobs: int, cases, what: str,
                     cpu: int = FLAT_CPU, vacuous_on_budget: bool = False) -> None:
    """Run (label, (source, expected), may_refuse, seeded) cases on the bounded
    compiler from a thread pool, RLIMIT_AS 2 GiB and RLIMIT_CPU `cpu`: success
    (the Python value) or a clean rc 3; a signal, the arena trap (exit 70), a
    CPU-budget kill or a wrong value is a FAIL. vacuous_on_budget: a case sized
    under the stack budget that the budget refuses never ran the walks it is
    there to exercise, so that refusal FAILs too."""
    def one(case):
        label, (src, exp), may_refuse, seeded = case
        t0 = time.time()
        with tempfile.TemporaryDirectory(dir=td) as sub:
            got = native_bounded(stage1b, src.encode(), pathlib.Path(sub), seeded, cpu=cpu)
        ok = got == exp or (may_refuse and got[:2] == ("refused", 3) and "(lane." not in got[2])
        if vacuous_on_budget and got[0] == "refused" and "stack budget" in str(got[2:]):
            ok = False
            label += " VACUOUS: refused by the token budget, the walks never ran"
        return ok, (f"bounded {what} {label} ({len(src)} B): native={got[:3]} Python={exp}"
                    + (" (a clean rc-3 refusal is accepted)" if may_refuse else "")
                    + f" [{time.time() - t0:.0f} s]")
    with ThreadPoolExecutor(jobs) as ex:
        for ok, msg in ex.map(one, cases):
            rep.check(ok, msg)


def flat_matrix_section(rep: Report, stage1b: pathlib.Path, td: pathlib.Path, jobs: int) -> None:
    """Giant flat statement lists in every statement position."""
    cases = [(label, prog, may_refuse, True) for label, prog, may_refuse in SOURCES["flat.matrix"]()]
    parallel_bounded(rep, stage1b, td, jobs, cases, "flat", vacuous_on_budget=True)


def oracle_section(rep: Report, so_path, stage1, td: pathlib.Path) -> None:
    """The oracle .so's heap (see _cf_oracle): the free contract of main.mind,
    every fixture and a corpus slice through both .so entries under glibc's
    free checking, and the .so's emit of this tree's own source (the self-host
    loop's oracle leg) == the stage1 the frozen seed derives from it."""
    bad = O.free_lint(compiler_library().decode())
    rep.check(not bad, "oracle free contract: every __mind_free in main.mind frees a __mind_alloc result"
                       + (f" -- VIOLATIONS: {bad}" if bad else ""))
    if so_path is None:
        print("  (MINDC_SO not set: the .so heap and self-emit checks need the oracle .so)")
        return
    ok, why = O.run_checked_child(pathlib.Path(__file__), "heap", str(so_path), td / "heap.out")
    rep.check(ok, f"oracle .so heap: fixtures + corpus slice through selftest_native_elf_stage and "
                  f"selftest_native_elf_u under glibc.malloc.check=3: {why}")
    # A twin refusal is the silent-zero class: nb_trace_hash returns 0 and the
    # strict self-emit below is 0 B while the stage entry still builds stage1.
    tout = td / "twin_refusals.txt"
    ok, why = O.run_checked_child(pathlib.Path(__file__), "twin", str(so_path), tout)
    lines = tout.read_text().splitlines() if tout.exists() else ["missing"]
    rep.check(ok and lines == ["0"],
              f"mic@3 twin refuses no function of this tree's combined source "
              f"(selftest_twin_refusals): refused={lines[0]} names={lines[1:]}; {why}")
    if stage1 is None:
        return
    out = td / "so_self.elf"
    ok, why = O.run_checked_child(pathlib.Path(__file__), "self", str(so_path), out)
    got = out.read_bytes() if out.exists() else b""
    want = stage1.read_bytes()
    rep.check(ok and got == want,
              f"oracle .so self-emit (selftest_native_elf_u on this tree's combined source, malloc-checked): "
              f"{len(got)} B {'==' if got == want else '!='} frozen-seed stage1 {len(want)} B; {why}")


def so_child(mode: str, so_path: str, out: str) -> int:
    fixtures = sorted(FIXTURES.glob("*.mind"))
    corpus = [src.encode() for _, src, _, _ in C.corpus(11, 40)]
    self_src = compiler_library() + b"\n" + (_HERE / "selfhost_driver.mind").read_bytes()
    if mode == "twin":
        return O.twin_child(so_path, out, BLOB, self_src)
    return O.child(mode, so_path, out, BLOB, fixtures, corpus, self_src)


def bounded_section(rep: Report, stage1b: pathlib.Path, td: pathlib.Path, cases) -> None:
    for label, (bsrc, bexp), may_refuse, seeded in cases:
        t0 = time.time()
        got = native_bounded(stage1b, bsrc.encode(), td, seeded)
        if bexp[0] == "refused":
            ok = got[:2] == bexp  # an expected clean refusal: rc 3, no ELF
        else:
            ok = got == bexp or (may_refuse and got[:2] == ("refused", 3) and "(lane." not in got[2])
        rep.check(ok, f"bounded {label} ({len(bsrc)} B): native={got[:3]} Python={bexp}"
                      + (" (a clean rc-3 refusal is accepted)" if may_refuse else "")
                      + f" [{time.time() - t0:.0f} s]")


def deep_extra_sections(rep: Report, stage1b, stage1, td: pathlib.Path) -> None:
    """stage1 None: the bounded compiler fed a v1 image; else the default-profile compiler's deep cases."""
    for label, (dsrc, dexp), seeded in (SOURCES["deep.v1"]() if stage1 is None else ()):
        t0 = time.time()
        got = native_bounded(stage1b, dsrc.encode(), td, seeded, v2=False)
        rep.check(got[:2] == dexp, f"{label} ({len(dsrc)} B): native={got[:2]} (must refuse, rc 3)"
                                   f" [{time.time() - t0:.0f} s]")
    if stage1 is None:
        return
    for label, (dsrc, dexp), may_refuse, seeded in SOURCES["deepdefault"]() + SOURCES["deepdefault.capacity"]():
        t0 = time.time()
        try:
            got, _ = native(stage1, dsrc.encode(), td, seeded)
        except subprocess.TimeoutExpired:
            got = ("compile-timeout", 600)
        ok = got == dexp or (may_refuse and got[:2] == ("refused", 3) and "(lane." not in got[2])
        rep.check(ok, f"default-profile {label} ({len(dsrc)} B): native={got[:3]} Python={dexp}"
                      + (" (a clean rc-3 refusal is accepted)" if may_refuse else "")
                      + f" [{time.time() - t0:.0f} s]")


def g_harness(c) -> None:
    harness_checks(c.rep, c.jobs, c.td)


def g_oracle(c) -> None:
    print("[cf] oracle .so heap (free contract, malloc-checked fixtures, self-emit == stage1)")
    oracle_section(c.rep, c.so, c.stage1, c.td)


def g_fixtures(c) -> None:
    print("[cf] fixtures (hand-derived expectations, census rules A1 A6 A7 A9 L1 L2 L3 O1 O2 O3)")
    for f in SOURCES["fixtures"]():
        c.rep.check(*check_fixture(f, c.stage1, c.mindc, c.so))


def g_corpus(c) -> None:
    a, rep = c.a, c.rep
    cases = [(n, s, e, ba, c.stage1, c.mindc) for n, s, e, ba in
             SOURCES["corpus"](a.seeds, a.count, a.shadow_seeds, a.shadow_count)]
    print(f"[cf] corpus: {len(cases)} generated programs (seeds {a.seeds} x {a.count}, shadow profile "
          f"seeds {a.shadow_seeds} x {a.shadow_count}), native vs MLIR vs Python")
    st = {"three_way": 0, "native_eq_python_mlir_limit": 0, "native_eq_python_mlir_defect": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for name, src, exp, ba, got, mres in ex.map(corpus_case, cases):
            if not rep.check(got == exp, f"corpus {name}: native={got} python={exp}"):
                if len(rep.fails) <= 3:
                    print(src)
                continue
            if mres[0] == "nobuild":
                rep.check(MLIR_LIMIT in mres[1],
                          f"corpus {name}: native == Python; MLIR build refused: {mres[1][-90:]!r}")
                if MLIR_LIMIT in mres[1]:
                    st["native_eq_python_mlir_limit"] += 1
                continue
            if mres != exp and ba:
                # pinned MLIR defect families (see _cf_corpus.has_branch_assign
                # and, for the shadow profile, _cf_corpus.has_loop_shadow)
                why = ("MLIR loses a value-if branch assignment or carries a loop-body shadow"
                       if name.startswith("cfshadow_") else "MLIR loses a value-if branch assignment")
                rep.check(True, f"corpus {name}: native == Python {exp}; MLIR {mres} (pinned: {why})")
                st["native_eq_python_mlir_defect"] += 1
                continue
            if not rep.check(mres == exp, f"corpus {name}: native == MLIR == Python {exp}"
                             if mres == exp else
                             f"corpus {name}: mlir={mres} python={exp} (native agrees with python)"):
                if len(rep.fails) <= 3:
                    print(src)
                continue
            st["three_way"] += 1
    print(f"  corpus: {st['three_way']} three-way equal (native == MLIR == Python), "
          f"{st['native_eq_python_mlir_limit']} native == Python where MLIR refuses "
          f"'{MLIR_LIMIT}', {st['native_eq_python_mlir_defect']} native == Python where MLIR "
          f"hits a pinned defect (value-if branch assignment / loop-body shadow), "
          f"{len(cases) - sum(st.values())} divergent")


def g_capdefault(c) -> None:
    rep, stage1, td = c.rep, c.stage1, c.td
    print("[cf] capacity (census X1: giant function)")
    for label, (psrc, pexp) in SOURCES["capdefault.programs"]():
        got, _ = native(stage1, psrc.encode(), td)
        rep.check(got == pexp, f"{label}, {len(psrc)} B: native={got} Python={pexp}")
    for ok, msg in scaling_checks(image, stage1):
        rep.check(ok, msg)
    for label, (xsrc, xexp), may_refuse, seeded in SOURCES["capdefault"]():
        got, _ = native(stage1, xsrc.encode(), td, seeded)
        if xexp[0] == "refused":
            ok = got[:2] == xexp  # an expected clean refusal: rc 3, no ELF
        else:
            ok = got == xexp or (may_refuse and got[:2] == ("refused", 3) and "(lane." not in got[2])
        rep.check(ok, f"default-profile {label} ({len(xsrc)} B): native={got[:3]} Python={xexp}"
                      + (" (a clean rc-3 refusal is accepted)" if may_refuse else ""))


def g_bounded(c) -> None:
    print("[cf] capacity, bounded production profile (768 MiB arena / 384 MiB stack, RLIMIT_AS 2 GiB)")
    bounded_section(c.rep, c.stage1b, c.td, SOURCES["bounded"]())


def g_flat(c) -> None:
    print(f"[cf] giant flat statement lists, bounded profile: stage1 (bounded) = {c.stage1b}")
    bounded_section(c.rep, c.stage1b, c.td, SOURCES["flat"]())
    flat_matrix_section(c.rep, c.stage1b, c.td, c.jobs)


def g_deep(c) -> None:
    print(f"[cf] deep trees, bounded profile: stage1 (bounded) = {c.stage1b}")
    bounded_section(c.rep, c.stage1b, c.td, SOURCES["deep"]())
    deep_extra_sections(c.rep, c.stage1b, None, c.td)


def g_deepdefault(c) -> None:
    deep_extra_sections(c.rep, c.stage1b, c.stage1, c.td)


def g_capacity(c) -> None:
    print(f"[cf] whole-program capacity, bounded profile: stage1 (bounded) = {c.stage1b}")
    parallel_bounded(c.rep, c.stage1b, c.td, c.jobs, SOURCES["capacity"](), "capacity", cpu=CAP_CPU)


def g_refusal(c) -> None:
    print("[cf] clean refusal")
    got, _ = native(c.stage1, REFUSE_ADDR.encode(), c.td)
    c.rep.check(got[0] == "refused" and got[1] == 3,
                f"address-taking HOME function: clean rc-3 refusal, no ELF (got {got[:2]})")


# Every group of the full run, in run order, and the groups each section flag runs. No section flag runs
# every group. scripts/gate_runner_wiring_lint.py reads these two literals and requires the calls of
# ci.yml to run each group exactly once. A section call that needs a compiler takes it from --stage1 /
# --stage1-bounded (made once by --derive-only DIR) or derives it from the frozen seed itself.
GROUPS = ("harness", "oracle", "fixtures", "corpus", "capdefault", "bounded", "flat", "deep", "deepdefault",
          "capacity", "refusal")
FLAGS = {"harness-only": ("harness",), "oracle-only": ("oracle",), "fixtures-only": ("fixtures",),
         "corpus-only": ("corpus",), "default-only": ("capdefault", "refusal"), "bounded-only": ("bounded",),
         "flat-only": ("flat",), "deep-only": ("deep", "deepdefault"), "capacity-only": ("capacity",)}
RUN = {"harness": g_harness, "oracle": g_oracle, "fixtures": g_fixtures, "corpus": g_corpus, "capdefault": g_capdefault,
       "bounded": g_bounded, "flat": g_flat, "deep": g_deep, "deepdefault": g_deepdefault, "capacity": g_capacity,
       "refusal": g_refusal}
ASSERTED = {"derive": 2, "harness": 13, "oracle": 4, "fixtures": 24, "corpus": 800, "capdefault": 11, "bounded": 6,
            "flat": 31, "deep": 26, "deepdefault": 25, "capacity": 33, "refusal": 1}  # verdicts of each group, measured
NEED_S1 = {"oracle", "fixtures", "corpus", "capdefault", "deepdefault", "refusal"}
NEED_SB = {"bounded", "flat", "deep", "deepdefault", "capacity"}


def pick(given, fut):
    """The compiler a section runs: the given file, else the one derived in the background."""
    return pathlib.Path(given).resolve() if given else (fut.result() if fut else None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", default=os.environ.get("CF_STAGE1"))
    ap.add_argument("--stage1-bounded", default=os.environ.get("CF_STAGE1_BOUNDED"))
    ap.add_argument("--seeds", default=CORPUS[0])
    ap.add_argument("--count", type=int, default=CORPUS[1])
    ap.add_argument("--shadow-seeds", default=CORPUS[2])
    ap.add_argument("--shadow-count", type=int, default=CORPUS[3])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--so-child", nargs=3, metavar=("MODE", "SO", "OUT"), help=argparse.SUPPRESS)
    ap.add_argument("--derive-only", metavar="DIR", help="derive both compilers from the frozen seed into DIR "
                    "(stage1.elf, stage1_bounded.elf, stage1.manifest) and stop")
    ap.add_argument("--list-cases", action="store_true", help="print <source>TAB<case> of every generated case and stop")
    for flag, groups in FLAGS.items():
        ap.add_argument("--" + flag, dest="sections", action="append_const", const=flag, help="run only: " + ", ".join(groups))
    a = ap.parse_args()
    if a.so_child:
        return so_child(*a.so_child)
    if a.list_cases:
        print("\n".join(case_rows()))
        return 0
    if a.derive_only and a.sections:
        ap.error("--derive-only runs no group: it cannot be combined with a section flag")
    want = {g for flag in a.sections or () for g in FLAGS[flag]}
    groups = [g for g in GROUPS if g in want or not want]
    mindc = os.environ.get("MINDC_BIN") or str(_REPO / "target" / "release" / "mindc")
    need1 = a.derive_only or (not NEED_S1.isdisjoint(groups) and not a.stage1)
    needb = a.derive_only or (not NEED_SB.isdisjoint(groups) and not a.stage1_bounded)
    if not SEED.exists() and (need1 or needb):
        print(f"BLOCKED: frozen seed {SEED} missing")
        return 2
    if not pathlib.Path(mindc).exists():  # every call needs it: a section that passed without one is a vacuous pass
        print(f"BLOCKED: MINDC_BIN (an MLIR-capable mindc) not found at {mindc}")
        return 2
    if "oracle-only" in (a.sections or ()) and not os.environ.get("MINDC_SO"):
        print("BLOCKED: --oracle-only needs MINDC_SO (the oracle .so)")
        return 2
    for given, used in ((a.stage1, NEED_S1), (a.stage1_bounded, NEED_SB)):  # a given compiler is the one --derive-only made
        why = check_manifest(pathlib.Path(given).resolve()) if given and not a.derive_only and not used.isdisjoint(groups) else None
        if why:
            print(f"BLOCKED: {why}")
            return 2
    so = None
    if os.environ.get("MINDC_SO") and {"oracle", "fixtures"} & set(groups):  # only these two groups read the oracle .so
        # Strict freshness (an oracle older than the sources is refused). The
        # twin leg is optional: without MINDC_SO it is skipped, never rebuilt.
        from _selfhost_so import resolve_so
        so = resolve_so()
    rep = Report()
    with tempfile.TemporaryDirectory() as tdn, ThreadPoolExecutor(2) as ex:
        td = pathlib.Path(a.derive_only or tdn)
        td.mkdir(parents=True, exist_ok=True)
        f1 = ex.submit(derive_stage1, td) if need1 else None
        fb = ex.submit(derive_stage1_bounded, td) if needb else None
        if a.derive_only:
            made = (f1.result(), fb.result())  # both futures first: the manifest binds the files that they wrote
            write_manifest(td)
            for f in made:
                rep.check(elf_ok(f) and check_manifest(f) is None, f"derived {f} ({f.stat().st_size} B): ELF, bound in {td}/stage1.manifest")
            return 1 if rep.fails else 0
        c = SimpleNamespace(a=a, rep=rep, td=td, jobs=a.jobs, mindc=mindc, so=so,
                            stage1=pick(a.stage1, f1), stage1b=pick(a.stage1_bounded, fb))
        for g in groups:
            RUN[g](c)
    print(f"\n  ETXTBSY retries absorbed over the whole run: {_etxtbsy_retries[0]}")
    print(f"SDLC-GATE self_host_native_cf ran={rep.passed + len(rep.fails)} fail={len(rep.fails)}")
    if rep.fails:
        print(f"FAIL ({len(rep.fails)}): " + "; ".join(rep.fails[:6]))
        return 1
    print("ALL PASS  (" + (", ".join(groups) if want else "stage1 general control flow: fixtures == hand-derived "
          "== MLIR, corpus native == MLIR == Python, giant fn compiles in the default and the bounded profile, "
          "clean refusal") + ")")
    return 0


if __name__ == "__main__":
    sys.exit(main())
