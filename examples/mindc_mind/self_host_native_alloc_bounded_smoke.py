"""Bounded-profile allocator gate (W11c): grow-on-demand arena, C-runtime
alloc/realloc/free parity, and a deterministic out-of-memory exit, all under
RLIMIT_AS = 2 GiB.

The bounded profile (v2 stdin header: 768 MiB arena + 1 MiB guard + 384 MiB
stack) loads under a 2 GiB address-space limit, but its bump arena used to be
a hard 768 MiB ceiling with a no-op free. This gate builds the CURRENT tree's
compiler with that allocator, natively, in SELF_BUILD_LAYOUT (384 MiB of stack do not hold its source):

  B1 = frozen default seed (testdata/selfhost_loop/stage1.elf) + v2 + tree source
  B2 = B1 + v2 + tree source           (under the cap; emitted by the tree's emitter)
  B3 = B2 + v2 + tree source           (under the cap; B3 == B2 required)

so B2 is the tree's emitter running in an image that uses the tree's allocator
(free-list reuse and overflow growth included); B3 == B2 proves that allocator
does not change what the compiler emits. B2 then compiles every fixture in
testdata/native_alloc_bounded/ under the cap and each emitted program runs
under the cap. Expected exit codes and stdout come from hand computation (in
each fixture's header comment, restated in CASES). When MINDC_BIN is set each
portable fixture is also built through the MLIR backend and run under the same
cap, as an emitter-independent oracle.

Allocator runtime (testdata/native_alloc_bounded/rt/): bounded images start
with one shared runtime blob (alloc/free/realloc, boundary-tag merging, bins
with a non-empty bitmap, top-of-heap return, in-place realloc growth). The gate
assembles alloc_rt.s with the system assembler, (a) runs the C stress harness
alloc_rt_harness.c over it (random alloc/free/realloc traces against a model
with a full heap walk after every operation, the C-runtime edge cases and the
grow/free/interleaved loops) and (b) checks that B2 and the first fixture image
start with exactly that blob, patched for the layout of each (the byte chunks
in main.mind are generated from it by rt/gen_mind.py). Missing as/objcopy or a
C compiler prints SKIP for those checks only.

Start rows (start_rows of self_host_arena_growth_smoke.py): the calls of the system that the start code and each step
of the heap make, in the four kinds of image, and the line and status 70 when the system refuses one of them.

Default-profile rows (testdata/native_alloc_default/): each program is fed
directly (v1 header) to the compiler under test and the image must have the class
that nb_alloc_select.mind chooses: RECLAIM starts with the runtime blob (default
layout constants, overflow base = arena base) and BUMP does not and equals the base
compiler's image. Each image runs to its expected exit status and output; a RECLAIM
image holds its peak resident size under 64 MiB, ends a full arena with exit status
70 and the line `error: native arena exhausted`, and repeats its result on a second
run (a row that ends with 70 on a second and a third run, the count of blocks included). With MINDC_BIN set, the portable rows also run through the MLIR backend
(a cross-check, not the reference). Emission-context rows (ctx_rows): the NSI_STDIN_V1 adapter built from the tree makes an image with ctx != 0 of a source with and
without the ret0 line; both stop at the user call (exit 70) and are equal but for the note digest. A REFUSED row is a program with a free in a loop that the
native lowering refuses: exit status 3, no image, and exactly the generic refusal line. A row of STD_UNIT_ROWS is a std module's source with a driver after it
(the module is no native seed module); its image's own peak resident size (VmHWM) stays under the row's bound.

Reclaim: the compiler's own arena mark/reclaim code (nb_arena_reclaim_free_list
and helpers, extracted from main.mind by name) is compiled with a driver and
run natively over the runtime: after each reclaim the cursor must sit exactly
at the mark (no stale word between blocks), the heap must tile, and no binned
block may survive above the checkpoint (exit 42; 1..12 name the failed check).

Peak VmPeak (sampled from /proc/<pid>/status) and ru_maxrss (wait4) are
printed for every compile and run.

Flags:
  --compiler PATH  skip the derivation and use PATH, a compiler in the self-build layout (a B2 of --keep) or the default one
  --base-compiler PATH|NAME  (the CI form, needs MINDC_BIN) a compiler minted from the base sources, or the name of a planted change
                   (optin_dead: bit 5 clear) that is minted here: the default-profile rows of class BUMP and
                   the no-line twins must give its image byte for byte
  --mutant NAME    mint a compiler from a scratch copy of the sources with ONE planted change
                   (testdata/native_alloc_mutants.tsv), run the default-profile rows with it and exit 0 only when
                   a row named for that change in MUTANT_ROWS goes red (the mutant is killed)
  --keep DIR       copy the derived B1/B2/B3 compilers into DIR
Exit 0 = ALL PASS, 1 = a FAIL, 2 = BLOCKED (missing fixture/seed).
"""

import hashlib
import os
import pathlib
import re
import resource
import struct
import subprocess
import sys
import tempfile
import threading
import time

_HERE = pathlib.Path(__file__).parent.resolve()
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
from self_host_loop_smoke import build_seed, is_static_elf  # noqa: E402
from self_host_arena_growth_smoke import start_rows  # noqa: E402
from _selfhost_alloc_rows import (memory_ranges, BASE_ROWS, CASES, CTX_PROGRAM, LINE_PREFIX, LITERAL_USER_ROWS, MUTANT_ROWS, MUTANTS, parts_record_fits,  # noqa: E402
                                OPTIN_ROWS, RET0_LINE, RET0_ROWS, TWIN_STDOUT, generated_row, user_alloc)
from _selfhost_alloc_rows import _extract_fns as extract_fns  # noqa: E402  (one copy of the extractor, shared with the generated rows)
from _selfhost_so import resolve_mindc  # noqa: E402
from _selfhost_sources import BOUNDED_LAYOUT, COMPILER_COMPONENTS, SELF_BUILD_LAYOUT, capture_bundle, self_mode_image, start_child  # noqa: E402

AS_CAP = 2 * 1024**3
LAYOUT_MAGIC = int.from_bytes(b"MINDLAY\x01", "little")
BOUNDED = BOUNDED_LAYOUT  # the user's profile: each fixture image. The compiler that builds them has SELF_BUILD_LAYOUT
DEFAULT_SEED = _HERE / "testdata" / "selfhost_loop" / "stage1.elf"
FIX = _HERE / "testdata" / "native_alloc_bounded"
OOM_DIAG = b"error: native arena exhausted\n"
REFUSED_DIAG = b"error[backend-native]: unsupported construct\n"
# A whole self-compile takes ~1 min on an idle machine but more than 15 min
# on a heavily shared one; the derivation stages get an hour each so load
# alone cannot kill them (rc -9) and turn the gate red.
DERIVE_TIMEOUT = 3600
FAILS: list[str] = []


def report(ok: bool, name: str, detail: str) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)
    if not ok:
        FAILS.append(name)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run(argv, stdin: bytes, *, cap=True, timeout=900):
    """Run a child (nice 15, RLIMIT_AS=2 GiB when `cap`). Returns
    (rc, stdout, stderr, wall_s, vmpeak_kib, maxrss_kib, vmhwm_kib)."""
    def limit() -> None:
        os.nice(15)
        if cap:
            resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))
    t0 = time.monotonic()
    p = start_child(argv, stdin, popen=True, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, preexec_fn=limit)
    peak = [0, 0]  # VmPeak, VmHWM (KiB) of the running image
    stop = threading.Event()

    def sample() -> None:
        status = pathlib.Path(f"/proc/{p.pid}/status")
        while not stop.is_set():
            try:
                # Below 8192 KiB the exact Rss too: the kernel batches VmHWM per CPU, and a small image can read 0.
                text = status.read_text() + (status.with_name("smaps_rollup").read_text() if peak[1] < 8192 else "")
                for i, key in enumerate(("VmPeak", "VmHWM|Rss")):
                    peak[i] = max([peak[i], *map(int, re.findall(rf"^(?:{key}):\s+(\d+)", text, re.M))])
            except (OSError, ValueError):
                pass
            stop.wait(0.02)
    th = threading.Thread(target=sample, daemon=True)
    th.start()
    out, err = [], []
    readers = [threading.Thread(target=lambda: out.append(p.stdout.read())),
               threading.Thread(target=lambda: err.append(p.stderr.read()))]
    for r in readers:
        r.start()
    deadline = time.monotonic() + timeout
    while True:
        pid, status, ru = os.wait4(p.pid, os.WNOHANG)
        if pid:
            break
        if time.monotonic() > deadline:
            p.kill()
            pid, status, ru = os.wait4(p.pid, 0)
            break
        time.sleep(0.01)
    p.returncode = os.waitstatus_to_exitcode(status)
    stop.set()
    for r in readers:
        r.join()
    return (p.returncode, out[0], err[0], time.monotonic() - t0, peak[0], ru.ru_maxrss, peak[1])


def v2_image(user: bytes) -> bytes:
    """[v2 hdr][user_lo][src_len][std prefix + user]: a user program. Compiler source goes through v2_compiler_image."""
    combined, _, user_lo = build_seed()
    return _v2_frame(combined[:user_lo] + user, user_lo, BOUNDED)


def v2_compiler_image() -> bytes:
    """The v2 image of the whole compiler source, in the layout in which it builds itself: send it through self_mode_image."""
    combined, _, user_lo = build_seed()
    return _v2_frame(combined, user_lo, SELF_BUILD_LAYOUT)


def _v2_frame(combined: bytes, user_lo: int, layout: tuple[int, int, int]) -> bytes:
    return (struct.pack("<qqqq", LAYOUT_MAGIC, *layout)
            + struct.pack("<qq", user_lo, len(combined)) + combined)


def start_shape(elf: bytes, td: pathlib.Path) -> tuple[str, int] | None:
    """(class, bytes of the program behind it) of the start of an image: start_rt.s assembled for the layout that the header
    names, once for each kind, has to stand there byte for byte with the ELF entry on its `start`. None: no kind fits."""
    phnum, entry = struct.unpack_from("<H", elf, 56)[0], struct.unpack_from("<Q", elf, 24)[0]
    heads = [struct.unpack_from("<IIQQQQQQ", elf, 64 + 56 * i) for i in range(phnum)]
    code = next(h for h in heads if h[0] == 1 and h[1] == 5)
    (_, arena), (stack, size) = memory_ranges(elf)
    mib = (stack + size - ARENA_ADDR + 1048575) >> 20
    more = b"; build the program with --native-profile bounded to need 1153 MiB" if (arena, size) == (1 << 30, 1 << 32) else b""
    line, end = b"error: cannot reserve %d MiB of memory" % mib + more + b"\n", 64 + 56 * phnum
    (td / "line.txt").write_bytes(line)
    front = code[2] != 0  # the literals and the line stand in front of the code
    begin, base = (code[2], code[3]) if front else (end, code[3] + end)
    for cls, kind in (("RECLAIM", {}), ("BUMP", {"BUMP": 1}), ("BUMP", {"BUMP": 1, "RET0": 1})):
        syms = {"ARENA": arena, "STACK": stack, "SLEN": size, "LINE": len(line), **kind, **({"TEXT": 0x80_0000 + end} if front else {})}
        obj, binf = td / "start_rt.o", td / "start_rt.bin"
        subprocess.run(["as", "--64", "-I", str(td), *(x for k, v in syms.items() for x in ("--defsym", f"{k}={v}")), "-o", str(obj),
                        str(RT / "start_rt.s")], check=True, timeout=120)
        subprocess.run(["objcopy", "-O", "binary", "-j", ".text", str(obj), str(binf)], check=True, timeout=120)
        names = subprocess.run(["nm", str(obj)], capture_output=True, text=True, check=True, timeout=120).stdout.splitlines()
        want, at = binf.read_bytes(), int(next(n for n in names if n.endswith(" start")).split()[0], 16)
        if elf[begin:begin + len(want)] == want and entry == base + at and (not front or elf[end:end + len(line)] == line):
            return cls, begin + len(want)
    return None


# The prefix of the runtime, as shapes: RT_OPEN, RT_ENTRY and RT_JUMP of src/build/native_bridge/entry.rs.
RT_PREFIX = re.compile(rb"(?:\xbf.{4}|\x48\xbf.{8}\x48\x81\xc7\x18\x02\0\0)"
                       rb"(?:\x48\x8d\x05.{4}|\x48\xab|\x48\x83\xc0.|\x48\x05.{4}|\x48\x89\x47.)+\xe9(.{4})", re.S)


def behind_runtime(elf: bytes, at: int) -> int:
    """The program behind the start: `at`, or the place where the jump of the runtime that stands there goes."""
    m = RT_PREFIX.match(elf, at)
    return m.end() + struct.unpack("<i", m[1])[0] if m else at


def write_exec(d: pathlib.Path, name: str, data: bytes) -> pathlib.Path:
    p = d / name
    p.write_bytes(data)
    p.chmod(0o755)
    return p


def describe(tag: str, r) -> str:
    rc, out, err, wall, vmpeak, rss, hwm = r
    return (f"{tag} rc={rc} out={len(out)}B wall={wall:.1f}s "
            f"VmPeak={vmpeak} KiB maxrss={rss} KiB VmHWM={hwm} KiB")


def derive(td: pathlib.Path) -> pathlib.Path | None:
    img = v2_compiler_image()
    r = run([str(DEFAULT_SEED)], self_mode_image(img, DEFAULT_SEED), cap=False, timeout=DERIVE_TIMEOUT)
    print("        " + describe("B1 (frozen default seed + v2, uncapped)", r), flush=True)
    if r[0] != 0 or not is_static_elf(r[1]):
        report(False, "derive/B1", f"rc={r[0]} err={r[2][-200:]!r}")
        return None
    exe, stages, peaks = write_exec(td, "B1.elf", r[1]), [], []
    for k in (2, 3):
        r = run([str(exe)], self_mode_image(img, exe), timeout=DERIVE_TIMEOUT)
        peaks.append(r[4])
        print("        " + describe(f"B{k} (under AS cap)", r) + f" sha256={sha(r[1])[:16]}",
              flush=True)
        if r[0] != 0 or not is_static_elf(r[1]):
            report(False, f"derive/B{k}", f"rc={r[0]} err={r[2][-200:]!r}")
            return None
        stages.append(r[1])
        exe = write_exec(td, f"B{k}.elf", r[1])
    arena, stack, guard = SELF_BUILD_LAYOUT
    want = [(0x100_0000, arena), (0x100_0000 + arena + guard, stack)]
    report(stages[0] == stages[1], "derive/fixed-point",
           f"B2 == B3 under RLIMIT_AS=2 GiB ({len(stages[0])} B sha256={sha(stages[0])[:16]})")
    report(memory_ranges(stages[0]) == want, "derive/layout", f"ranges {memory_ranges(stages[0])}")
    # B2 is emitted by B1, whose image still runs the historical allocator; B3
    # is emitted by B2, which runs the bounded allocator. The self-compile must
    # not need more address space under the new allocator (it may not even
    # spill into the overflow region: the arena checkpoints keep reclaiming).
    report(0 < peaks[1] <= peaks[0] + 65536, "derive/self-compile-footprint",
           f"VmPeak B2-run {peaks[0]} KiB, B3-run {peaks[1]} KiB (limit B2-run + 64 MiB)")
    return td / "B2.elf"


# ---- the allocator runtime blob (testdata/native_alloc_bounded/rt/) ----
RT = FIX / "rt"
ARENA_ADDR = 0x100_0000


def rt_layout(layout: tuple[int, int, int] = BOUNDED) -> dict[int, int]:
    """Placeholder byte -> value for an explicit layout (see alloc_rt.s)."""
    arena, stack, guard = layout
    st = ARENA_ADDR + arena - 4096
    ob = ARENA_ADDR + arena + guard + stack + guard
    return {1: ARENA_ADDR, 2: ARENA_ADDR + 8, 3: st, 4: ob, 5: ARENA_ADDR + 16, 6: ob + 8}


def rt_assemble(td: pathlib.Path, *defs: str, heap: tuple[int, int] = (ARENA_ADDR, 1 << 30)) -> bytes | None:
    """Assemble alloc_rt.s (RET0: the return-0 blob, KEEP: the one with the entry that keeps the first bytes, STEPS: the copy that counts) with the system assembler; None when unavailable.
    A CAP blob has the addresses of its heap (start, bytes) in the code: the default layout, or the arena of a harness run."""
    obj, binf = td / f"alloc_rt{'_'.join(defs)}.o", td / f"alloc_rt{'_'.join(defs)}.bin"
    syms = [d + "=1" for d in defs] + ([f"A={heap[0]:#x}", f"ARENA={heap[1]:#x}"] if "CAP" in defs else [])
    try:
        a = subprocess.run(["as", "--64", *(x for d in syms for x in ("--defsym", d)), "-o", str(obj), str(RT / "alloc_rt.s")],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        if a.returncode != 0:
            report(False, "rt/assemble", a.stderr.decode(errors="replace")[-300:])
            return None
        o = subprocess.run(["objcopy", "-O", "binary", "-j", ".text", str(obj), str(binf)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    except FileNotFoundError:
        print("  SKIP  rt/assemble: no GNU as/objcopy on PATH")
        return None
    if o.returncode != 0:
        report(False, "rt/assemble", o.stderr.decode(errors="replace")[-300:])
        return None
    return binf.read_bytes()


def keep_forms(comp: pathlib.Path, td: pathlib.Path) -> None:
    """The three forms with the entry that keeps bytes (nb_opt_clear.mind), in an image of a program of CLEAR.tsv: default layout without and with a
    call of realloc, explicit layout. The bytes are those of the assembler, and the program gives its answer."""
    row = next(ln.split("\t") for ln in (_HERE / "testdata/native_rows/CLEAR.tsv").read_text().splitlines() if ln.startswith("whole_block\t"))
    plain = "// mind: native_opt = full\n" + row[3]
    grown = plain.replace("let p = make(20, 10, 33);", "let g = __mind_realloc(__mind_alloc(64), 6400); let p = make(20, 10, 33);")
    for tag, source, defs in (("NORE", plain, ("CAP", "KEEP", "NORE")), ("realloc", grown, ("CAP", "KEEP")), ("explicit", plain, ("KEEP",))):
        c = run([str(comp)], v2_image(source.encode()) if tag == "explicit" else program_image(source.encode()), cap=False)
        report(c[0] == 0 and c[1][:4] == b"\x7fELF" and (source != plain) == (tag == "realloc"), f"rt/keep/{tag}/compile", describe("compile", c))
        if c[1][:4] == b"\x7fELF":
            check_blob(f"keep-{tag}", c[1], rt_assemble(td, *defs), rt_layout() if tag == "explicit" else rt_layout_default())
            got = run([str(write_exec(td, f"keep_{tag}.elf", c[1]))], b"", cap=tag == "explicit")[0]  # the default layout reserves 5 GiB
            report(got == int(row[2]), f"rt/keep/{tag}/run", f"rc={got} (want {row[2]})")


def rt_layout_default() -> dict[int, int]:
    """The same for the default layout: arena 1 GiB, no overflow region (OB = A)."""
    st = ARENA_ADDR + (1 << 30) - 4096
    return {1: ARENA_ADDR, 2: ARENA_ADDR + 8, 3: st, 4: ARENA_ADDR, 5: ARENA_ADDR + 16, 6: ARENA_ADDR + 8}


def rt_patch(raw: bytes, vals: dict[int, int] | None = None) -> bytes:
    vals, out, i = vals or rt_layout(), bytearray(raw), 0
    while i + 8 <= len(out):
        if out[i] in vals and out[i + 1:i + 8] == b"\x11" * 7:
            out[i:i + 8] = struct.pack("<Q", vals[out[i]])
            i += 8
        else:
            i += 1
    return bytes(out)


def check_blob(tag: str, elf: bytes, raw: bytes | None, vals: dict[int, int] | None = None) -> None:
    """Behind its start (start_rt.s) the emitted image must have the assembled,
    layout-patched runtime blob, byte-for-byte."""
    if raw is None:
        return
    want = rt_patch(raw, vals)
    with tempfile.TemporaryDirectory() as tdn:
        shape = start_shape(elf, pathlib.Path(tdn))
    if shape is None:
        report(False, f"rt/blob/{tag}", "the start of the image is not start_rt.s")
        return
    off = shape[1]
    got = elf[off:off + len(want)]
    first = next((k for k in range(len(want)) if k >= len(got) or got[k] != want[k]), None)
    report(first is None, f"rt/blob/{tag}",
           f"{len(want)} B at file offset 0x{off:x}" + ("" if first is None else
           f" first difference at blob offset {first}"))


# (blob, arena bytes, mode, seed, steps, flags) of alloc_rt_harness.c. RET0 = the return-0 blob, its user entries called too. CAP = the forms of the default
# layout, NORE without realloc. KEEP = the blob whose entry keeps the first k bytes, half of the requests go there. Mode 9 in 2 MiB: a block that ends with
# the region and keeps all. Mode 7: what a realloc in place leaves behind the request, in each form that has a realloc.
RT_RUNS = (*((b, 0x20_0000, 7, 1, 0, f) for b, f in (("", ""), ("RET0", "r"), ("KEEP", "k"), ("CAP", "c"), ("CAP_RET0", "cr"), ("CAP_KEEP", "ck"))),
           ("", 0x100_0000, 9, 1, 0, ""), ("RET0", 0x20_0000, 9, 1, 0, "cr"), ("", 0x20_0000, 9, 2, 0, "c"), ("STEPS", 0x4000_0000, 5, 1, 50000, ""),
           ("", 0x100_0000, 1, 5, 20000, ""), ("", 0x100_0000, 0, 6, 20000, ""), ("", 0x100_0000, 2, 7, 20000, ""), ("RET0", 0x2_0000, 1, 8, 20000, "cr"),
           ("CAP", 0x20_0000, 9, 3, 0, "c"), ("CAP", 0x100_0000, 0, 5, 20000, "c"), ("CAP", 0x100_0000, 2, 5, 20000, "c"), ("CAP_STEPS", 0x4000_0000, 5, 1, 20000, "c"),
           ("CAP_NORE", 0x20_0000, 9, 3, 0, "cn"), ("CAP_NORE", 0x100_0000, 0, 5, 20000, "cn"), ("CAP_RET0", 0x20_0000, 9, 3, 0, "cr"), ("CAP_RET0", 0x2_0000, 1, 8, 20000, "cr"),
           ("RET0", 0x4_0000, 0, 9, 20000, "r"), ("", 0x100_0000, 6, 2, 20000, ""), ("", 0x100_0000, 3, 2, 10000, ""), ("", 0x100_0000, 4, 2, 10000, ""),
           ("KEEP", 0x20_0000, 9, 1, 0, "ck"), ("KEEP", 0x20_0000, 1, 4, 20000, "ck"), ("KEEP", 0x4_0000, 0, 9, 20000, "k"), ("KEEP", 0x100_0000, 2, 7, 20000, "k"),
           ("CAP_KEEP", 0x20_0000, 9, 1, 0, "ck"), ("CAP_KEEP", 0x20_0000, 1, 4, 20000, "ck"), ("CAP_KEEP", 0x100_0000, 2, 7, 20000, "ck"),
           ("CAP_KEEP_NORE", 0x20_0000, 9, 1, 0, "ckn"), ("CAP_KEEP_NORE", 0x100_0000, 0, 9, 20000, "ckn"))


def run_rt_harness(td: pathlib.Path, stop: bool = False) -> None:
    """Compile and run the model test over the assembled blobs: each size and its edges, random alloc/free/realloc against a model
    that owns each word, with a walk over the whole heap after every operation, full arenas, and the growth gate: no request looks
    at a free block, however long the program ran. stop: end at the first red run (a planted fault)."""
    exe, cc = td / "alloc_rt_harness", os.environ.get("CC", "cc")
    if rt_assemble(td) is None:
        return
    try:
        c = subprocess.run([cc, "-O2", "-w", "-o", str(exe), str(RT / "alloc_rt_harness.c")],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=300)
    except FileNotFoundError:
        print(f"  SKIP  rt/harness: no C compiler ({cc})")
        return
    if c.returncode != 0:
        return report(False, "rt/harness-build", c.stderr.decode(errors="replace")[-300:])
    for blob, arena, mode, seed, steps, flags in RT_RUNS:
        if rt_assemble(td, *(blob.split("_") if blob else ()), heap=(0x1000_0000, arena)) is None:
            return
        try:
            r = run([str(exe), str(td / f"alloc_rt{blob}.bin"), hex(arena), str(mode), str(seed), str(steps), flags], b"", cap=False, timeout=60 if stop else 600)
        except subprocess.TimeoutExpired:
            r = (None, b"time-out", b"", 0.0)
        tail = r[1].decode(errors="replace").strip().splitlines()[-1:] or [""]
        report(r[0] == 0 and tail[0].startswith("GREEN"), f"rt/harness/mode={mode},{blob or 'plain'},{flags or 'open'}", f"rc={r[0]} wall={r[3]:.1f}s {tail[0]}")
        if stop and FAILS:
            return


# ---- arena mark/reclaim (the compiler's own nb_arena_reclaim_free_list) ----
# The fixture is the REAL main.mind code (extracted by name) plus a driver: it
# runs natively over the runtime blob and checks the cursor after each reclaim
# (exactly the mark's position: no stale word between blocks), the heap tiling
# and that no listed block survives above the checkpoint.
RECLAIM_FNS = ("nb_load_addr", "nb_rodata_addr", "nb_arena_addr", "nb_running_arena_bytes",
               "nb_own_mark", "nb_running_arena_scan", "nb_arena_reclaim_free_list", "nb_rfl_lo",
               "nb_rfl_end", "nb_rfl_purge", "nb_rfl_purge_list", "nb_rfl_settle",
               "nb_rfl_find_list", "nb_rfl_unlink", "nb_rfl_set_prev")
RECLAIM_PARTS = {"main.mind": RECLAIM_FNS, "nb_own_head.mind": ("nboh_at",)}


def reclaim_rows(comp: pathlib.Path, td: pathlib.Path, old: str = "", new: str = "") -> None:
    """The reclaim code of main.mind (old -> new: a planted change) under both drivers; the random rounds also over the bins of the frozen seed."""
    fns = "".join(extract_fns((_HERE / part).read_text(), names) for part, names in RECLAIM_PARTS.items())
    assert not old or fns.count(old) == 1, f"the planted text matches {fns.count(old)} times"
    fns = fns.replace(old, new) if old else fns
    marks, rounds = ((fns + (RT / f"reclaim_{n}.mind").read_text()).encode() for n in ("marks", "rounds"))
    for tag, who, img, want in (("marks", comp, v2_image(marks), 42), ("rounds", comp, program_image(rounds), 44),
                                ("rounds_bounded", comp, v2_image(rounds), 44), ("rounds_seed", DEFAULT_SEED, program_image(rounds), 44)):
        c = run([str(who)], self_mode_image(img, who) if tag == "marks" else img, cap=False)
        ok = c[0] == 0 and c[1].startswith(b"\x7fELF")
        r = run([str(write_exec(td, f"reclaim_{tag}.elf", c[1]))], b"", cap=False, timeout=300) if ok else c
        report(ok and (r[0], r[2]) == (want, b""), f"reclaim/{tag}", describe("run" if ok else "compile", r) + f" (want rc={want}) {r[1][-90:] if ok else r[2][-160:]!r}")


DEFAULT_FIX = FIX.parent / "native_alloc_default"
# name -> (class, exit status, stdout, arguments, also checked through the MLIR backend): BASE_ROWS
# (testdata/native_alloc_default_rows.tsv), the ret0 rows and the literal rows with a user call.
DEFAULT_ROWS = {
    **BASE_ROWS,
    **{n: (cls, rc, TWIN_STDOUT.get(n, b""), (), False) for n, (cls, rc) in {**RET0_ROWS, **OPTIN_ROWS}.items()},
    **{n: ("RECLAIM", 70, b"", (), False) for n in LITERAL_USER_ROWS},
}
GENERATED_ROWS = (
    "cell_zero", "arm_deref_assign", "arm_deref_assign_callee", "realloc_blocked", "ctl_bumpy", "ctl_bumx", "ctl_after_code",
    "ctl_crlf", "mutrec_nofree", "exhaust_struct", "exhaust_array", "exhaust_field", "walk_mark",
    "bump_overshoot", "bump_exact_fill", "ref_store_free",
) + tuple(RET0_ROWS) + tuple(OPTIN_ROWS) + LITERAL_USER_ROWS
RECLAIM_MAXRSS_KIB = 65536
# KiB that the program itself keeps: the grow rows drop the last block of 1 MiB of each of 600 rounds without a free
LIVE_KIB = {"dyn_free_loop": 3 * 65536, "grow_two_loops": 600 * 1024, "grow_two_loops_calls": 600 * 1024}
# row -> (std module, driver composed after it, bound of the image's VmHWM in KiB; x25519_chain measured 2080 to 2088)
STD_UNIT_ROWS = {"x25519_chain": ("std/x25519.mind", "tests/native_alloc_std_drivers/x25519_chain_driver.mind", 4096)}


def row_source(name: str, src_dir: pathlib.Path) -> bytes:
    if name in GENERATED_ROWS:
        return generated_row(name, src_dir)
    if name in STD_UNIT_ROWS:
        return b"\n".join((_REPO / path).read_bytes() for path in STD_UNIT_ROWS[name][:2])
    return (DEFAULT_FIX / f"{name}.mind").read_bytes()


def program_image(source: bytes) -> bytes:
    """The v1 (default layout) direct-feed protocol: [user_lo][src_len][std prefix + program]."""
    std = capture_bundle(_REPO).std_prefix
    return struct.pack("<qq", len(std), len(std) + len(source)) + std + source


def default_rows(comp: pathlib.Path, base: pathlib.Path | None, td: pathlib.Path, raw: bytes | None,
                 src_dir: pathlib.Path = _HERE, only: set[str] | None = None) -> None:
    prologue = b"\xbf" + struct.pack("<I", rt_layout_default()[3] + 536) + b"\x48\x8d\x05"  # the first bytes of a CAP blob
    names = sorted([p.stem for p in DEFAULT_FIX.glob("*.mind")] + list(GENERATED_ROWS) + list(STD_UNIT_ROWS))
    drivers = {_REPO / row[1] for row in STD_UNIT_ROWS.values()}  # a driver directory holds these drivers only
    if sorted(DEFAULT_ROWS) != names or {q for d in drivers for q in d.parent.glob("*.mind")} != drivers:
        report(False, "default/rows", f"fixtures {names} or drivers {sorted(map(str, drivers))} differ from the row table")
        return
    forms: set[str] = set()
    for name, (cls, want_rc, want_out, args, portable) in DEFAULT_ROWS.items():
        if only is not None and name not in only:
            continue
        src = DEFAULT_FIX / f"{name}.mind"
        source = row_source(name, src_dir)
        c = run([str(comp)], program_image(source), cap=False, timeout=900)
        if cls == "REFUSED":
            report((c[0], c[1], c[2]) == (want_rc, b"", REFUSED_DIAG), f"default/{name}",
                   describe("compile", c) + f" err={c[2][-80:]!r} (want a refusal, exit status {want_rc})")
            continue
        if c[0] != 0 or not c[1].startswith(b"\x7fELF"):
            report(False, f"default/{name}", describe("compile", c) + f" err={c[2][-160:]!r}")
            continue
        elf = c[1]
        shape = start_shape(elf, td)
        runtime = shape is not None and elf[shape[1]:shape[1] + len(prologue)] == prologue
        report(shape is not None and shape[0] == cls and runtime == (cls == "RECLAIM"), f"default/{name}/class",
               f"{cls}: start {shape and shape[0]}, the runtime follows: {runtime}")
        form = "RET0" if user_alloc(source) else "CAP" if struct.pack("<I", rt_layout_default()[3] + 552) in elf else "NORE"  # a call of realloc names its word
        if cls == "RECLAIM" and raw and form not in forms:  # the first row of each form
            forms.add(form)
            check_blob(f"default-{form}", elf, rt_assemble(td, "CAP", form), rt_layout_default())
        if (cls == "BUMP" or name in OPTIN_ROWS) and (base is None or user_alloc(source)):
            print(f"  NOTE  default/{name}/base-identity: no --base-compiler given, or a user allocation call (declared change); not asserted")
        if (cls == "BUMP" or name in OPTIN_ROWS) and base is not None and not user_alloc(source):
            b = run([str(base)], program_image(source), cap=False, timeout=900)
            report(b[1] == elf, f"default/{name}/base-identity",
                   f"{len(elf)} B, sha256={sha(elf)[:16]} vs base {len(b[1])} B sha256={sha(b[1])[:16]}")
        exe = write_exec(td, f"default_{name}.elf", elf)
        r = run([str(exe), *args], b"", cap=False, timeout=900)
        want_err = OOM_DIAG if want_rc == 70 else b""
        ok = (r[0], r[1], r[2]) == (want_rc, want_out, want_err)
        if cls == "RECLAIM":
            # a child starts with the harness's own resident size; 1 MB blocks that stay live touch whole huge pages
            if want_rc not in (70, 44):
                ok = ok and r[5] < resource.getrusage(resource.RUSAGE_SELF).ru_maxrss + RECLAIM_MAXRSS_KIB + LIVE_KIB.get(name, 0)
            if name in STD_UNIT_ROWS:  # the image's own peak, sampled; 0 = the sampler never read it
                ok = ok and 0 < r[6] < STD_UNIT_ROWS[name][2]
            for _ in range(2 if want_rc in (70, 44) else 1):  # a row that ends at the cap repeats its result in 3 of 3 runs
                r2 = run([str(exe), *args], b"", cap=False, timeout=900)
                ok = ok and (r2[0], r2[1], r2[2]) == (r[0], r[1], r[2])
        report(ok, f"default/{name}/run", describe("run", r) + f" stdout={r[1]!r} stderr={r[2][-60:]!r} (want rc={want_rc})")
        if portable and name != "dyn_free_loop":
            m = mlir_oracle(src, td)
            if m is None:
                print(f"  SKIP  default/{name}/mlir: MINDC_BIN not set")
            elif m[0] == "build-failed":
                print(f"  NOTE  default/{name}/mlir: the MLIR backend refuses the build (rc={m[1]}); no cross-check")
            else:
                report((m[0], m[1]) == (want_rc, want_out), f"default/{name}/mlir", describe("MLIR run", m) + f" stdout={m[1]!r}")


def start_check(comp: pathlib.Path, td: pathlib.Path) -> None:
    """start_rows over the images of `comp`: the calls of the start code, and what a refused one does."""
    def build(kind: str, source: bytes) -> bytes:
        c = run([str(comp)], v2_image(source) if kind == "bounded" else program_image(source), cap=False)
        if c[0] != 0 or not c[1].startswith(b"\x7fELF"):
            raise RuntimeError(f"start/{kind}: " + describe("compile", c) + f" err={c[2][-160:]!r}")
        return c[1]
    start_rows(build, td, report)


def selfcompile_default(comp: pathlib.Path) -> None:
    """The compiler's own source carries the opt-out line: compiled with the default layout it is a
    BUMP image (no runtime prologue at its entry), so the compiler stays on the bump allocator."""
    combined, _, user_lo = build_seed()
    c = run([str(comp)], self_mode_image(struct.pack("<qq", user_lo, len(combined)) + combined, comp),
            cap=False, timeout=DERIVE_TIMEOUT)
    if c[0] != 0 or not c[1].startswith(b"\x7fELF"):
        report(False, "default/selfcompile", describe("compile", c) + f" err={c[2][-160:]!r}")
        return
    with tempfile.TemporaryDirectory() as tdn:
        shape = start_shape(c[1], pathlib.Path(tdn))
    report(shape is not None and shape[0] == "BUMP", "default/selfcompile/class",
           f"the compiler's own image ({len(c[1])} B, sha256={sha(c[1])[:16]}): start {shape and shape[0]}, BUMP expected")


CTX_PARTS = tuple(f"examples/mindc_mind/{n}.mind" for n in (
    "native_dynamic_layout", "native_emission_context", "native_dynamic", "native_dynamic_image", "native_dynamic_allocator",
    "native_libc_startup", "native_libc_io", "native_source_image"))


def note_masked(elf: bytes) -> bytes:
    """`elf` with the 32-byte source digest of its note zeroed: a comment line changes nothing else in an image."""
    phoff = struct.unpack_from("<Q", elf, 32)[0]
    for i in range(struct.unpack_from("<H", elf, 56)[0]):
        ptype, _, off = struct.unpack_from("<IIQ", elf, phoff + i * 56)
        if ptype == 4:
            return elf[:off + 20] + bytes(32) + elf[off + 52:]
    return elf


def ctx_rows(comp: pathlib.Path, td: pathlib.Path, src_dir: pathlib.Path = _HERE) -> None:
    """Images of an emission context (ctx != 0). The adapter native_source_driver.mind (NSI_STDIN_V1) composed with the compiler
    parts of `src_dir` is built by `comp` and fed CTX_PROGRAM without and with the ret0 line. Want: both images stop at the user
    call (exit 70 and the exhaustion line) and equal each other except for the source digest of the note (base-identity)."""
    b = capture_bundle(src_dir.parents[1], COMPILER_COMPONENTS + CTX_PARTS, driver="examples/mindc_mind/native_source_driver.mind")
    unit = b.std_prefix + b.library_bytes + b"\n" + b.by_role("driver")[0].data
    pk = struct.pack("<6q", LAYOUT_MAGIC, *SELF_BUILD_LAYOUT, len(b.std_prefix), len(unit)) + unit
    a = run([str(comp)], self_mode_image(pk, comp), cap=False, timeout=DERIVE_TIMEOUT)
    if a[0] != 0 or not a[1].startswith(b"\x7fELF"):
        report(False, "default/ctx_image/adapter", describe("build", a) + f" err={a[2][-160:]!r}")
        return
    adapter, imgs = write_exec(td, "ctx_adapter.elf", a[1]), {}
    for leg, src in (("noline", CTX_PROGRAM), ("line", RET0_LINE.encode() + CTX_PROGRAM)):
        c = run([str(adapter)], b"MINDNSI1" + struct.pack("<5q", 32, 0, len(src) + 16, 0, len(src)) + src, cap=False, timeout=900)
        imgs[leg] = c[1] if c[0] == 0 else b""
        r = run([str(write_exec(td, f"ctx_{leg}.elf", imgs[leg]))], b"", cap=False, timeout=900) if imgs[leg][:4] == b"\x7fELF" else c
        report((r[0], r[2]) == (70, OOM_DIAG), f"default/ctx_image/{leg}", describe("run", r) + f" stderr={r[2][-60:]!r} (want rc=70 and the exhaustion line)")
    same = imgs["line"][:4] == b"\x7fELF" and note_masked(imgs["line"]) == note_masked(imgs["noline"])
    report(same, "default/ctx_image/base-identity", f"{len(imgs['line'])} B with the line, {len(imgs['noline'])} B without it; equal but for the note digest")


def mint_planted(name: str, td: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    """Mint a compiler from a scratch copy of the tree with the planted change `name`: (compiler, scratch repo)."""
    import shutil
    path, old, new = MUTANTS[name]
    scratch = td / f"repo_{name}"
    (scratch / "examples/mindc_mind/testdata/selfhost_loop").mkdir(parents=True)
    shutil.copytree(_REPO / "std", scratch / "std")
    shutil.copy2(_REPO / "Mind.toml", scratch / "Mind.toml")
    for f in _HERE.glob("*.mind"):
        shutil.copy2(f, scratch / "examples/mindc_mind" / f.name)
    shutil.copy2(DEFAULT_SEED, scratch / "examples/mindc_mind/testdata/selfhost_loop/stage1.elf")
    target = scratch / "examples/mindc_mind" / path
    text = target.read_text()
    if text.count(old) != 1:
        print(f"BLOCKED  mutant {name}: the planted text matches {text.count(old)} times in {path}")
        raise SystemExit(2)
    target.write_text(text.replace(old, new))
    from _selfhost_sources import mint_stage2
    mint_stage2(td / f"{name}.elf", repo=scratch, hops=1 if name.startswith(("start_", "keep_")) else 2)
    return td / f"{name}.elf", scratch


def rt_mutant_run(name: str, path: str, old: str, new: str) -> int:
    """A planted fault of the runtime's assembly: the harness runs the changed blob, no mint. 0 = killed."""
    global RT
    text, harness = (_HERE / path).read_text(), (RT / "alloc_rt_harness.c").read_bytes()
    assert text.count(old) == 1, f"mutant {name}: the planted text matches {text.count(old)} times in {path}"
    with tempfile.TemporaryDirectory() as tdn:
        td = RT = pathlib.Path(tdn)  # rt_assemble and the harness read their sources here
        (td / "alloc_rt_harness.c").write_bytes(harness)
        (td / "alloc_rt.s").write_text(text.replace(old, new))
        run_rt_harness(td, True)
    hit = any(f.startswith(tuple(MUTANT_ROWS[name])) for f in FAILS)
    print(f"MUTANT {name}: {'KILLED' if hit else 'SURVIVED'} (red: {', '.join(FAILS)})")
    return 1 - hit


def mutant_run(name: str) -> int:
    """Mint a compiler from a scratch copy of the tree with the planted change, run the default-profile rows
    (and the self-compile class check) with it. 0 = a row went red (killed), 1 = every row passed (survived)."""
    if MUTANTS[name][0].endswith(".s"):
        return rt_mutant_run(name, *MUTANTS[name])
    if name.startswith("rfl_"):  # the reclaim: its functions stand in a program of their own, --compiler builds it
        with tempfile.TemporaryDirectory() as tdn:
            reclaim_rows(pathlib.Path(sys.argv[sys.argv.index("--compiler") + 1]).resolve(), pathlib.Path(tdn), *MUTANTS[name][1:])
        print(f"MUTANT {name}: {'KILLED' if FAILS else 'SURVIVED'} (red: {', '.join(FAILS)})")
        return 0 if FAILS else 1
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        comp, scratch = mint_planted(name, td)
        if name.startswith(("start_", "keep_")):  # the start code: its rows judge what a program does, the byte check of its text stays out.
            # The shipped rows of rt_alloc_keep: the comparison with the assembler is the judge, no program shows such a byte.
            (start_check if name.startswith("start_") else keep_forms)(comp, td)
            left = sorted(MUTANT_ROWS[name] - set(FAILS))
            print(f"MUTANT {name}: {'SURVIVED' if left else 'KILLED'} (each row of {sorted(MUTANT_ROWS[name])} must go red; still green: {left}; red: {', '.join(FAILS)})")
            return 1 if left else 0
        default_rows(comp, None, td, None, scratch / "examples/mindc_mind", MUTANT_ROWS[name])  # no other row can kill it
        if name in ("directive_ignored", "select_always"):
            selfcompile_default(comp)
        if name.startswith("ctx_"):
            ctx_rows(comp, td, scratch / "examples/mindc_mind")
    red = [f for f in FAILS if f.startswith("default/")]
    hit = [f for f in red if f.split("/")[1] in MUTANT_ROWS[name]]
    print(f"MUTANT {name}: {'KILLED' if hit else 'SURVIVED'} (a row of {sorted(MUTANT_ROWS[name])} must go red; "
          f"{len(hit)} of {len(red)} red verdicts are in that set: {', '.join(hit[:6])}{' ...' if len(hit) > 6 else ''})")
    return 0 if hit else 1


def mlir_oracle(src: pathlib.Path, td: pathlib.Path):
    mindc = os.environ.get("MINDC_BIN")
    if not mindc:
        return None
    # Build an isolated copy: a fixture inside the repo would resolve the repo's
    # Mind.toml project and link every sibling fixture's object with it.
    proj = td / f"mlir_{src.stem}"
    proj.mkdir()
    (proj / src.name).write_bytes(src.read_bytes())
    art = proj / (src.stem + ".mlir.elf")
    r = subprocess.run([str(pathlib.Path(mindc).resolve()), "build", "--backend", "mlir", src.name,
                        "--emit", "binary", "--out", str(art)],
                       cwd=proj, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
    if r.returncode != 0 or not art.exists():
        return ("build-failed", r.returncode, r.stderr.decode(errors="replace")[-200:])
    return run([str(art)], b"")


def doc_bump_ends() -> bool:
    """The BUMP bullet of docs/native-closure-lane.md says how the two bump end rows end."""
    text = " ".join((_REPO / "docs" / "native-closure-lane.md").read_text().split())
    bullet = text.partition(" - BUMP: ")[2].partition(" - RECLAIM: ")[0]
    ends = {DEFAULT_ROWS[n][1] for n in ("bump_overshoot", "bump_exact_fill")}
    return ends == {70} and "writes `error: native arena exhausted` on stderr and ends with status 70" in bullet


def main(argv: list[str]) -> int:
    if os.environ.get("MINDC_BIN"):
        resolve_mindc()  # a handle that names no file ends the gate here, not behind minutes of native rows
    if not parts_record_fits():
        print("FAIL parts record: the route and both development drivers must allocate the largest offset + 8")
        return 1
    if not doc_bump_ends():
        print("FAIL doc bump ends: the BUMP bullet must say how bump_overshoot and bump_exact_fill end")
        return 1
    if "--mutant" in argv:
        return mutant_run(argv[argv.index("--mutant") + 1])
    if "--base-compiler" in argv and not os.environ.get("MINDC_BIN"):  # the CI form: red anyway, but only after all native rows
        print("  SKIP  mlir: MINDC_BIN not set, the CI form cannot compare its portable rows")
        return 1
    print(f"native bounded allocator gate (arena={BOUNDED[0]} stack={BOUNDED[1]} "
          f"guard={BOUNDED[2]}, AS cap={AS_CAP})", flush=True)
    for name in CASES:
        if not (FIX / f"{name.removeprefix(LINE_PREFIX)}.mind").exists():
            print(f"  BLOCKED  missing fixture {name}.mind")
            return 2
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        raw = rt_assemble(td)
        raw1 = rt_assemble(td, "RET0")
        run_rt_harness(td)
        base = argv[argv.index("--base-compiler") + 1] if "--base-compiler" in argv else None
        base = mint_planted(base, td)[0] if base in MUTANTS else base and pathlib.Path(base).resolve()
        if "--compiler" in argv:
            comp = pathlib.Path(argv[argv.index("--compiler") + 1]).resolve()
            print(f"        compiler (given): {comp} sha256={sha(comp.read_bytes())[:16]}")
        else:
            if not DEFAULT_SEED.exists():
                print("  BLOCKED  no frozen default seed")
                return 2
            comp = derive(td)
            if comp is None:
                print(f"FAIL ({len(FAILS)}): {', '.join(FAILS)}")
                return 1
            if "--keep" in argv:
                keep = pathlib.Path(argv[argv.index("--keep") + 1])
                keep.mkdir(parents=True, exist_ok=True)
                for k in (1, 2, 3):
                    write_exec(keep, f"B{k}.elf", (td / f"B{k}.elf").read_bytes())
            # B2 was emitted by the tree's emitter: it starts with the blob.
            check_blob("B2", (td / "B2.elf").read_bytes(), raw, rt_layout(SELF_BUILD_LAYOUT))
        seen: set[bool] = set()
        for name, (want_rc, want_out, portable) in CASES.items():
            src = FIX / f"{name.removeprefix(LINE_PREFIX)}.mind"
            text = (RET0_LINE.encode() if name.startswith(LINE_PREFIX) else b"") + src.read_bytes()
            c = run([str(comp)], v2_image(text))
            if c[0] != 0 or not c[1].startswith(b"\x7fELF"):
                report(False, f"case/{name}", describe("compile", c) + f" err={c[2][-160:]!r}")
                continue
            exe = write_exec(td, f"{name}.elf", c[1])
            if user_alloc(text) not in seen:  # the first case of each form of the bounded runtime
                seen.add(user_alloc(text))
                check_blob(name, c[1], (raw, raw1)[user_alloc(text)])
            r = run([str(exe)], b"")
            want_err = OOM_DIAG if want_rc == 70 else b""
            ok = (r[0], r[1], r[2]) == (want_rc, want_out, want_err)
            detail = (describe("compile", c) + "; " + describe("run", r)
                      + f" stdout={r[1]!r} stderr={r[2][-60:]!r} (want rc={want_rc} "
                      f"stdout={want_out!r})")
            if name == "oom_exit" and ok:
                r2 = run([str(exe)], b"")
                ok = (r2[0], r2[1], r2[2]) == (r[0], r[1], r[2])
                detail += f"; rerun rc={r2[0]} (deterministic={ok})"
            report(ok, f"case/{name}", detail)
            if portable:
                m = mlir_oracle(src, td)
                if m is None:
                    print(f"  SKIP  mlir/{name}: MINDC_BIN not set")
                elif m[0] == "build-failed":
                    report(False, f"mlir/{name}", f"MLIR build rc={m[1]} {m[2]!r}")
                else:
                    report((m[0], m[1]) == (want_rc, want_out), f"mlir/{name}",
                           describe("MLIR run", m) + f" stdout={m[1]!r}")
        reclaim_rows(comp, td)
        start_check(comp, td)
        keep_forms(comp, td)
        default_rows(comp, base, td, (raw, raw1))
        selfcompile_default(comp)
        ctx_rows(comp, td)
    if FAILS:
        print(f"FAIL ({len(FAILS)}): {', '.join(FAILS)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
