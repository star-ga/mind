"""Native stage1 census gate: top-level int consts (A8; string consts refuse), pointer casts (A2) and a
store intrinsic used as a value (a `w_set`-style store-tail helper).

What it proves, per fixture in testdata/native_misc/:
  * A stage1 compiler is built from THIS tree's main.mind by running the FROZEN
    pure-MIND seed (testdata/selfhost_loop/stage1.elf) on
    [std seed blob + main.mind + selfhost_driver.mind] — no Rust, no MLIR in that
    step. Each fixture is then fed to that stage1 (stdin protocol
    [user_lo][src_len][std blob + fixture], see selfhost_driver.mind).
  * `run` fixtures: the native ELF must build, run, and produce the HAND-COMPUTED
    exit code and stdout (written in the CASES table below, derived from the
    fixture text, never from either compiler), AND the MLIR build of the same
    file (`mindc build`) must produce the same exit code and stdout. Two
    independent oracles: arithmetic by hand, and the C-runtime/MLIR backend.
  * `run` fixtures also pin the TWIN invariant: the native ELF's 32-byte trace
    note (the pure-MIND mic@3 twin) must equal the Rust emit_mic3 reference note
    of the same seeded program (mindfuzz_self_host.RustRef, `cargo test
    _ref_mic3_dump`) — a construct the native path runs correctly but records
    differently from mindc-Rust is a divergence, not a pass. The twin is read through
    the library (MINDC_SO); the note of the image is this hash, or the hash of the
    source (type 2) for a program outside of the proven class.
  * `refuse` fixtures: stage1 must fail CLOSED (non-zero exit, 0 bytes of ELF).
    The MLIR leg is still run and must match the hand-computed outcome, so each
    refusal is pinned against what the program would have meant.

Env:
  MISC_MAIN_MIND  main.mind to build stage1 from (default: this tree's). Used to
                  show the gate RED on a base-tree copy or on a mutant.
  MINDC_BIN       mindc for the MLIR oracle leg (default: the shared resolver).
  MISC_JOBS       fixtures checked concurrently (default 3).
  MISC_ONLY       comma-separated fixture names to check (default: all).

Run:  python3 examples/mindc_mind/self_host_native_misc_census_smoke.py
"""
import concurrent.futures
import errno
import hashlib
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = pathlib.Path(__file__).parent.resolve()
sys.path.insert(0, str(HERE))
from _stdlib_manifest import seed_blob  # noqa: E402
from _selfhost_sources import compiler_library, self_mode_image, start_child  # noqa: E402
from mindfuzz_self_host import OracleUnavailable, RustRef, SelfHost, note_of_elf  # noqa: E402
from _selfhost_sources import core_limit_argv  # noqa: E402

FROZEN_SEED = HERE / "testdata" / "selfhost_loop" / "stage1.elf"
DRIVER = HERE / "selfhost_driver.mind"
FIX = HERE / "testdata" / "native_misc"
CACHE = pathlib.Path(tempfile.gettempdir()) / "native_misc_stage1_cache"

# (fixture, kind, native/hand want, MLIR want). A want is (exit, stdout) for a
# program that runs; "build-fail" for a program the MLIR front-end rejects, or
# "build-fail E####" when the code of the refusal is wanted too.
RUN, REFUSE = "run", "refuse"
# SOURCE: runs like RUN, but the twin must refuse the program (fail closed), so its note
# is the type-2 source note: sha256(seed blob + program), never a type-1 IR note.
SOURCE = "source"
# Programs without a file of their own.
TEXTS = {
    # 3 * 2^62 has the top bit: unsigned, the remainder is 5. A signed division gives -4.
    "a8_const_u64_top_bit": "const D: u64 = 3;\nfn main() -> i64 {\n    (D * 4611686018427387904) % 7\n}\n",
    # The record of a narrow `let` with a value-if, with numbers that fit: 44 + (4464 + 1 - 4400) = 109.
    "n2_let_valueif_fit": "fn fi(c: i64) -> i64 {\n    let y: i8 = if c == 1 { 44 } else { 5 };\n    return y;\n}\n"
                          "fn fu(c: i64) -> i64 {\n    let y: u16 = if c == 1 { 4464 } else { 5 };\n    let z: i64 = y + 1;\n"
                          "    return z - 4400;\n}\nfn main() -> i64 {\n    fi(1) + fu(1)\n}\n",
}
CASES = [
    # --- A8: top-level consts, trailing `;` optional ---------------------------
    ("a8_const_nosemi", RUN, (42, b"OK\n"), (42, b"OK\n")),
    ("a8_const_mixed", RUN, (7, b""), (7, b"")),
    # `1 + 2` with no `;`: a constant expression has its value now. The twin refuses the module.
    ("a8_refuse_constexpr", SOURCE, (3, b""), (3, b"")),
    ("a8_refuse_float_const", REFUSE, None, "build-fail"),
    # The reference converts the quotient of a constant that is no i64; the twin refuses it (twr_converts).
    ("a8_const_narrow_u8", SOURCE, (22, b""), (22, b"")),
    ("a8_const_narrow_types", RUN, (181, b""), (181, b"")),
    # Native divides a u64 without a sign since 0.10.9.
    ("a8_refuse_u64_const_div", SOURCE, (4, b""), (4, b"")),
    ("a8_const_u64_top_bit", SOURCE, (5, b""), (5, b"")),
    ("a8_const_usize", RUN, (8, b""), (8, b"")),
    ("a8_refuse_bool_const", REFUSE, None, "build-fail"),
    ("a8_refuse_const_assign", REFUSE, None, "build-fail E2009"),
    ("a8_refuse_const_compound", REFUSE, None, "build-fail"),
    ("a8_str_const", REFUSE, None, (22, b"hello hi\n")),
    ("a8_str_refuse_i64type", REFUSE, None, (3, b"")),
    # --- A2: pointer casts ---------------------------------------------------
    ("a2_ptrcast_ok", RUN, (59, b"ptr\n"), (59, b"ptr\n")),
    ("a2_refuse_src_i32let", REFUSE, None, (6, b"")),
    ("a2_refuse_src_u32let", REFUSE, None, (252, b"")),
    ("a2_refuse_src_f64let", REFUSE, None, (4, b"")),
    ("a2_refuse_src_unannotated", RUN, (45, b""), (45, b"")),
    ("a2_refuse_src_cmp", REFUSE, None, (2, b"")),
    ("a2_refuse_src_narrowcall", REFUSE, None, (8, b"")),
    ("a2_refuse_src_narrowparam", REFUSE, None, (5, b"")),
    ("a2_refuse_ptr_to_i32", REFUSE, None, (5, b"")),
    ("a2_refuse_ptr_to_u8", REFUSE, None, (44, b"")),
    ("a2_refuse_ptr_let_annotation", REFUSE, None, (10, b"")),
    # --- store intrinsic used as a value (returns 0) -------------------------
    ("st_tail_w_set", RUN, (40, b""), (40, b"")),
    ("st_let_init", RUN, (40, b""), (40, b"")),
    ("st_return_i32", RUN, (40, b""), (40, b"")),
    ("st_valueif_i8", RUN, (40, b""), (40, b"")),
    ("st_operand_i16", RUN, (40, b""), (40, b"")),
    ("st_tail_valueif_main", RUN, (40, b""), (40, b"")),
    ("st_tail_chain", RUN, (40, b""), (40, b"")),
    ("st_main_tail", RUN, (0, b""), (0, b"")),
    ("st_cond_use", RUN, (64, b""), (64, b"")),
    # one read position each, so a walker that skips that position goes red
    ("st_pos_if_cond", RUN, (15, b""), (15, b"")),
    ("st_pos_while_cond", RUN, (37, b""), (37, b"")),
    ("st_pos_assign", RUN, (8, b""), (8, b"")),
    ("st_pos_call_arg", RUN, (8, b""), (8, b"")),
    # N2: a typed let keeps its declared width in the trace note (note leg).
    ("n2_let_widths", RUN, (57, b""), (57, b"")),
    ("n2_let_fn_body", RUN, (38, b""), (38, b"")),
    # N2: assignments, 8/16-bit params and u64 bindings keep their declared type.
    ("n2_assign_widths", RUN, (153, b""), (153, b"")),
    ("n2_param_widths", RUN, (107, b""), (107, b"")),
    ("n2_u64_tag", RUN, (48, b""), (48, b"")),
    ("n2_call_arith", RUN, (50, b""), (50, b"")),
    ("n2_let_valueif_fit", RUN, (109, b""), (109, b"")),
    # N2 fail closed: shapes the twin does not wrap fall back to the source note.
    ("n2_assign_valueif", SOURCE, (44, b""), (44, b"")),
    ("n2_let_valueif_widths", SOURCE, (68, b""), (68, b"")),  # a cast in each arm
    ("n2_u64_valueif", SOURCE, (8, b""), (8, b"")),
    # --- a local fn with the name of an extern one: two declarations of one name -
    ("../native_scoped_fixed/sources/R18-foreign-local-name-collision", REFUSE, None, "build-fail E2720"),
    # --- A9: array literal elements folded by spec 3.2 (mic@3 twin == Rust) -
    ("a9_arr_fold", RUN, (44, b""), (44, b"")),
]


def selected_cases() -> list:
    only = [n for n in os.environ.get("MISC_ONLY", "").split(",") if n]
    if not only:
        return CASES
    known = {c[0] for c in CASES}
    unknown = [n for n in only if n not in known]
    if unknown:
        raise SystemExit(f"MISC_ONLY names unknown fixtures: {unknown}")
    return [c for c in CASES if c[0] in only]


def main_mind() -> pathlib.Path:
    return pathlib.Path(os.environ.get("MISC_MAIN_MIND", str(HERE / "main.mind")))


def _write_exec(path: pathlib.Path, data: bytes) -> pathlib.Path:
    path.write_bytes(data)
    os.chmod(path, 0o755)
    return path


def build_stage1() -> pathlib.Path:
    """stage1 = the frozen seed run on the chosen main.mind (cached by input sha)."""
    blob = seed_blob()
    combined = blob + compiler_library(main_mind().read_bytes()) + b"\n" + DRIVER.read_bytes()
    img = struct.pack("<qq", len(blob), len(combined)) + combined
    key = hashlib.sha256(FROZEN_SEED.read_bytes() + img).hexdigest()[:24]
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"stage1_{key}.elf"
    if out.exists():
        return out
    r = start_child([str(FROZEN_SEED)], self_mode_image(img, FROZEN_SEED), capture_output=True, timeout=1500)
    if r.returncode != 0 or r.stdout[:4] != b"\x7fELF":
        raise SystemExit(f"frozen seed failed to build stage1: rc={r.returncode} "
                         f"stderr={r.stderr[-400:]!r}")
    tmp = CACHE / f".{key}.{os.getpid()}"
    _write_exec(tmp, r.stdout)
    os.replace(tmp, out)
    return out


def native_compile(stage1: pathlib.Path, src: bytes) -> tuple[int, bytes, str]:
    blob = seed_blob()
    combined = blob + src
    img = struct.pack("<qq", len(blob), len(combined)) + combined
    r = start_child([str(stage1)], img, capture_output=True, timeout=900)
    return r.returncode, r.stdout, r.stderr.decode(errors="replace")[-300:]


def run_exe(path: pathlib.Path) -> tuple[int, bytes]:
    # A sibling worker's fork can briefly inherit the write descriptor of an
    # executable this worker just wrote; exec then fails with ETXTBSY until that
    # child execs. Retry that one error only.
    for attempt in range(50):
        try:
            r = subprocess.run(core_limit_argv([str(path)]), capture_output=True, timeout=120)
            return r.returncode, r.stdout
        except OSError as e:
            if e.errno != errno.ETXTBSY or attempt == 49:
                raise
            time.sleep(0.1)
    raise AssertionError("unreachable")


def mindc_bin() -> str:
    if os.environ.get("MINDC_BIN"):
        return os.environ["MINDC_BIN"]
    from _selfhost_so import resolve_mindc
    return resolve_mindc()


def mlir_outcome(src: pathlib.Path, work: pathlib.Path):
    # Build a COPY outside the repo: `mindc build` on a file inside the tree
    # would pick up the repository's Mind.toml and emit a cdylib instead. Each
    # fixture gets its own directory so concurrent builds never share the
    # project-local build products (target/, the build lock).
    work = work / f"mlir_{src.stem}"
    work.mkdir()
    copy = work / src.name
    copy.write_bytes(src.read_bytes())
    out = work / f"{src.stem}.mlir.bin"
    b = subprocess.run([mindc_bin(), "build", "--backend", "mlir", str(copy), "--release", "--out", str(out)],
                       capture_output=True, timeout=900, cwd=str(work))
    if b.returncode != 0 or not out.exists():
        codes = re.findall(rb"\bE\d{4}\b", b.stdout + b.stderr)
        return f"build-fail {codes[0].decode()}" if codes else "build-fail"
    return run_exe(out)


_TWIN = threading.Lock()  # one call of the library at a time


def check_case(stage1: pathlib.Path, twin: SelfHost, rust: RustRef, work: pathlib.Path, case) -> tuple[list[str], list[str]]:
    """Run every leg of ONE fixture; return (report lines, failure tags). Pure
    per-fixture state (its own scratch names under `work`), so fixtures can run
    concurrently and still print in CASES order."""
    name, kind, want, want_mlir = case
    lines: list[str] = []
    failures: list[str] = []
    src = FIX / f"{name}.mind"
    if name in TEXTS:
        src = work / f"{name}.mind"
        src.write_text(TEXTS[name])
    rc, out, err = native_compile(stage1, src.read_bytes())
    is_elf = rc == 0 and out[:4] == b"\x7fELF"
    if kind in (RUN, SOURCE):
        if not is_elf:
            got = f"compile rc={rc} {len(out)}B err={err.strip()[-120:]!r}"
            ok = False
        else:
            exe = _write_exec(work / f"{name}.native", out)
            got_run = run_exe(exe)
            got = f"run={got_run!r}"
            ok = got_run == want
            refd = work / f"ref_{name}"
            refd.mkdir()
            note = note_of_elf(out)
            blob = seed_blob()
            ref = hashlib.sha256(blob + src.read_bytes()).digest()
            nok = int.from_bytes(out[-44:-40], "little") == 2 and note == ref
            if kind == RUN:
                ref = rust.seeded_note(src.read_text(), refd)
                nok = nok or note == ref
                with _TWIN:
                    note = note_of_elf(twin.seeded_elf(blob + src.read_bytes(), len(blob)))
                nok = nok and note is not None and note == ref
            lines.append(f"[{'PASS' if nok else 'FAIL'}] note {name}: "
                         f"native={note.hex()[:16] if note else None} "
                         f"rust={ref.hex()[:16] if ref else None}")
            if not nok:
                failures.append(f"note:{name}")
        lines.append(f"[{'PASS' if ok else 'FAIL'}] native {name}: {got} want={want!r}")
    else:
        ok = rc != 0 and len(out) == 0
        lines.append(f"[{'PASS' if ok else 'FAIL'}] native refuse {name}: "
                     f"rc={rc} {len(out)}B (want non-zero rc, 0B)")
    if not ok:
        failures.append(f"native:{name}")
    got_mlir = mlir_outcome(src, work)
    mok = got_mlir == want_mlir or (want_mlir == "build-fail" and str(got_mlir).startswith(want_mlir))
    lines.append(f"[{'PASS' if mok else 'FAIL'}] mlir {name}: got={got_mlir!r} want={want_mlir!r}")
    if not mok:
        failures.append(f"mlir:{name}")
    return lines, failures


def main() -> int:
    if not FROZEN_SEED.exists():
        print(f"[FAIL] frozen seed missing: {FROZEN_SEED}")
        return 1
    stage1 = build_stage1()
    print(f"stage1 from {main_mind()} -> {stage1.name}")
    failures = []
    rust, twin = RustRef(HERE.parent.parent), SelfHost(pathlib.Path(os.environ["MINDC_SO"]))
    # Fixtures are independent subprocess work (stage1 compile, run, MLIR build,
    # Rust reference note), so a small pool keeps the gate inside run_gate's
    # default per-gate timeout on a loaded runner. Output stays in CASES order.
    cases = selected_cases()
    jobs = max(1, int(os.environ.get("MISC_JOBS", "3")))
    with tempfile.TemporaryDirectory(prefix="native_misc_") as tdn:
        work = pathlib.Path(tdn)
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            futs = [pool.submit(check_case, stage1, twin, rust, work, c) for c in cases]
            for fut in futs:
                lines, fails = fut.result()
                for line in lines:
                    print(line, flush=True)
                failures.extend(fails)
    if failures:
        print(f"FAIL ({len(failures)}): {', '.join(failures)}")
        return 1
    print(f"ALL PASS ({len(cases)} fixtures: native vs hand-computed, MLIR vs hand-computed, "
          f"native trace note vs Rust emit_mic3 note)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OracleUnavailable as e:
        sys.exit(f"[FAIL] BLOCKED: {e}")
