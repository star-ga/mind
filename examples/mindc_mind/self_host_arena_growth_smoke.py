"""
Self-host ARENA-GROWTH smoke (Rule-2c regression gate) — proves the frozen
pure-MIND stage0 can self-compile a GROWN source without tripping the fixed
1 GiB nb_arena capacity guard, and that the grown compile still CONVERGES
(stage1 == stage2 byte-identical).

WHY THIS EXISTS (2026-07-21 root-cause): the native self-host compiler runs in
a fixed 1 GiB bump arena (nb_arena_bytes(), main.mind ~19874) with NO free;
every allocation is permanently resident. The u -> trace_hash -> hb entry chain
lexed the full ~1.9 MB combined source THREE times (each full-source lex()
permanently occupies ~10s of MB via Vec doubling + leaked realloc copies), which
left the whole-compiler self-compile ~150 KB under the cap. Adding as little as
+1.3 KB of source (e.g. 7 one-if fns — the E2023 / E2005-E2103 type-checker-rule
ports) pushed a 2 MiB+8 allocation past the cap and fired the emitted
`cmp new_top, CAP; jae ok; ud2` guard => SIGILL (`stage1.elf exited -4` in
self_host_loop_smoke.py) — a capacity cliff, NOT a codegen bug. The fix
(selftest_native_elf_hb_from_tokens) threads the tokens already lexed by
selftest_native_elf_u into the _hb body instead of re-lexing, reclaiming enough
arena that the self-compile survives ~150+ extra fns of source growth.

THIS GATE: appends GROWTH_FNS (24) synthetic one-if fns — ~3x the size of the
type-checker-rule cluster that used to crash, and >3x the old 7-fn crash
threshold — to the combined self-host source, then asserts:
  1. the FROZEN stage0 compiles the grown source (exit 0, emits a static ELF)
     — this is the exact step that used to die with SIGILL (-4);
  2. stage1 (the grown compiler) itself runs the same grown source and emits
     stage2 == stage1 BYTE-IDENTICAL (full-width compare, convergence — the
     grown compiler is a working compiler, not just a survivor).
Fail-closed: any non-zero exit, empty/non-ELF emit, or stage1 != stage2 is a
FAIL (exit 1); a missing frozen fixture is BLOCKED (exit 2). No .so, no Rust,
no LLVM anywhere in the chain.

Run:  python3 examples/mindc_mind/self_host_arena_growth_smoke.py

start_rows below (the allocator smoke runs them) is how an image starts and how its heap opens step by step.
"""

import hashlib
import os
import pathlib
import resource
import stat
import struct
import subprocess
import sys
import tempfile

_HERE = pathlib.Path(__file__).parent.resolve()
_REPO = _HERE.parents[1]
_FROZEN = _HERE / "testdata" / "selfhost_loop" / "stage1.elf"
sys.path.insert(0, str(_HERE))
from _selfhost_sources import BOUNDED_LAYOUT, compiler_library, self_mode_image, start_child  # noqa: E402

_STDLIB_MODULES = [
    "arena", "async", "blas", "cli", "fs", "io", "io_canon", "iouring",
    "json", "map", "net", "process", "reactor", "regex", "ring", "sha256",
    "string", "time", "toml", "toml_date", "toml_dump", "toml_float", "toml_number", "toml_scan", "toml_string", "toml_table", "toml_value", "tui", "vec",
]

# 24 one-if fns ~= 3x the E2005/E2101/E2102/E2103 type-checker cluster; the
# pre-fix arena cliff fired at just 7 of these.
GROWTH_FNS = 24


def build_grown_stdin() -> bytes:
    std_dir = _REPO / "std"
    std_blob = b"\n".join(
        (std_dir / f"{m}.mind").read_bytes() for m in _STDLIB_MODULES
    ) + b"\n"
    main = compiler_library()
    growth = b"".join(
        (
            f"pub fn zz_arena_growth_probe_{i}(x: i64) -> i64 {{\n"
            f"    if x != 0 {{\n        return 1;\n    }}\n    0\n}}\n"
        ).encode()
        for i in range(GROWTH_FNS)
    )
    driver = (_HERE / "selfhost_driver.mind").read_bytes()
    combined = std_blob + main + b"\n" + growth + b"\n" + driver
    return struct.pack("<qq", len(std_blob), len(combined)) + combined


def run_elf(elf_path: pathlib.Path, stdin_image: bytes, what: str) -> bytes:
    r = start_child(
        [str(elf_path)], self_mode_image(stdin_image, elf_path), stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=180,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"{what} exited {r.returncode} (rc -4 == SIGILL == the nb_arena "
            f"capacity guard fired: the self-compile no longer fits the fixed "
            f"1 GiB arena — re-check for a new full-source re-lex / permanent "
            f"allocation on the selftest_native_elf_u path; NEVER grow the arena)"
        )
    if len(r.stdout) < 4096 or r.stdout[:4] != b"\x7fELF":
        raise RuntimeError(f"{what} emitted a non-ELF/empty image ({len(r.stdout)}B)")
    return r.stdout


# ---- the start of an image (start_rows; the allocator smoke runs them) ------
# What nb_start.mind does, seen from the system: the calls of the start and of each step of the heap, and what the program does
# when one of them is refused. The bytes are compared elsewhere (start_shape of the allocator smoke); a fault that stands in
# the text start_rt.s too passes there and not here.
_MMAP, _MPROTECT, _MADVISE, _WRITE, _EXIT = 9, 10, 28, 1, 60
HEAP, FULL_DIAG = 0x100_0000, b"error: native arena exhausted\n"
START_BLOCKS = 90  # blocks of 8,000,000 bytes: they fill most of the smaller heap


def start_program(kind: str, body: str) -> bytes:
    """fn main with `body` (what stands in front of a line `main:` are other functions); kind ret0: calls that return 0;
    list, bounded: a free in a loop, so the free-list runtime."""
    line = "// mind: native_alloc = ret0\n" if kind == "ret0" else ""
    if "main:\n" in body:
        head, body = body.split("main:\n")
        line = "// mind: native_opt = full\n" + line + head
    loop = ("    let mut j: i64 = 0;\n    while j < 1 {\n        let z: i64 = __mind_free(0);\n        j = j + 1;\n    }\n"
            if kind in ("list", "bounded") else "")
    takes = "argc: i64, argv: i64" if "argv" in body else ""
    return f"{line}fn main({takes}) -> i64 {{\n{loop}{body}}}\n".encode()


START_FILL = (f"    let q: i64 = __mind_alloc(64);\n    let mut i: i64 = 0;\n    while i < {START_BLOCKS} {{\n        let p: i64 = __mind_alloc(8000000);\n"
              "        if p == 0 {\n            return 9;\n        }\n        __mind_store_i64(p + 7999992, i);\n"
              "        i = i + 1;\n    }\n    return 5;\n")
START_LITTLE = "    let a: i64 = __mind_alloc(64);\n    __mind_store_i64(a, 5);\n    return __mind_load_i64(a);\n"
# The second block ends 8 bytes in front of the first border of 2 MiB; the word behind that border is read.
START_AHEAD = ("    let a: i64 = __mind_alloc(64);\n    let b: i64 = __mind_alloc(2097056);\n    __mind_store_i64(b + 2097048, 1);\n"
               "    return 4 + __mind_load_i64(b + 2097048) + __mind_load_i64(b + 2097064) + (b - a - 72);\n")
# The largest block of the bump heap, to its last word, and 8 bytes more than that.
START_LAST = ("    let a: i64 = __mind_alloc(1073741808);\n    __mind_store_i64(a + 1073741800, 5);\n"
              "    return __mind_load_i64(a + 1073741800);\n")
# The row kernels (nb_opt_rows_emit.mind) ask the word of the open end if a row lies in open memory, the box (nb_opt_surf_code.mind)
# writes what its loops write. Blocks of 3,000,000 bytes: `draw` puts a row at the first bytes, a box and a row at the last ones, and counts
# all bytes there; when a block is refused, it draws in the last one once more. KERNELS: `%fit3` and the box stand in the image.
START_ROWS = """fn row(p: i64, n: i64, c: i64) -> i64 {
    for x in 0..n {
        __mind_store_i16(p + x * 3, c);
        __mind_store_i8(p + x * 3 + 2, 7);
    }
    return 0;
}
fn box(p: i64, w: i64, x0: i64, y0: i64, x1: i64, y1: i64, c: i64) -> i64 {
    for y in y0..y1 {
        for x in x0..x1 {
            let i: i64 = p + (y * w + x) * 3;
            __mind_store_i16(i, c);
            __mind_store_i8(i + 2, 7);
        }
    }
    return 0;
}
fn sum(p: i64, n: i64) -> i64 {
    let mut s: i64 = 0;
    let mut x: i64 = 0;
    while x < n {
        s = s + __mind_load_i8(p + x);
        x = x + 1;
    }
    return s;
}
fn draw(b: i64, c: i64) -> i64 {
    let z: i64 = row(b, 100, c) + box(b + 2996400, 100, 1, 2, 100, 12, c) + row(b + 2999700, 100, c);
    if sum(b, 330) + sum(b + 2996370, 3630) != 1091 * (c + 7) {
        return 100;
    }
    return 0;
}
main:
    let mut b: i64 = __mind_alloc(3000000);
    let mut i: i64 = 1;
    let mut bad: i64 = 0;
    while i < 9 {
        bad = bad + draw(b, i);
        let p: i64 = __mind_alloc(3000000);
        if p == 0 {
            return 20 + i + bad + draw(b, 9);
        }
        b = p;
        i = i + 1;
    }
    return 5 + bad;
"""
KERNELS = (bytes.fromhex("486bc903"), bytes.fromhex("48be0100000100000100"))
# Run with the arguments b and c: 3 of them, and the first letters of both. The start leaves the stack as the system gave it.
START_ARGS = ("    let q: i64 = __mind_alloc(64);\n    __mind_store_i64(q, argc);\n"
              "    let b: i64 = __mind_load_i8(__mind_load_i64(argv + 8));\n    let c: i64 = __mind_load_i8(__mind_load_i64(argv + 16));\n"
              "    return __mind_load_i64(q) * 40 + (b - 97) * 10 + c - 97;\n")
# An image with an import: the loader runs in front of the start, and each library of it may take memory from the break.
START_IMPORT = b"""extern "C" {
    fn close(fd: i32) -> i32;
}
fn main() -> i64 {
    let p: i64 = __mind_alloc(5000000);
    __mind_store_i64(p + 4999992, 10);
    let fd: i64 = 0 - 1;
    return __mind_load_i64(p + 4999992) + (close(fd as i32) as i64);
}
"""
START_OVER = "    let a: i64 = __mind_alloc(1073741816);\n    if a == 0 {\n        return 9;\n    }\n    return 1;\n"


def open_end(pid: int, word: int) -> tuple[int, int]:
    """What the image believes and what is true: the end of the open part by the word at `word` (HEAP + 8 while nothing is open or the
    word can not be read yet), and the end of the memory from HEAP on that can be read and written."""
    end = HEAP
    for line in pathlib.Path(f"/proc/{pid}/maps").read_text().splitlines():
        lo, hi = (int(x, 16) for x in line.split()[0].split("-"))
        if lo == end and line.split()[1].startswith("rw"):
            end = hi
    try:
        with open(f"/proc/{pid}/mem", "rb", buffering=0) as mem:
            mem.seek(word)
            return HEAP + 8 + int.from_bytes(mem.read(8), "little"), end
    except OSError:
        return HEAP + 8, end


def grow_break(libc, pid: int, more: int) -> int:
    """The tracee stands in front of its first call of the system. It gets `more` bytes from the break there, as from a library that
    allocates before the program starts, and makes its own call after that. The first byte of the break, or 0 when the system said no."""
    import ctypes
    then, now = (ctypes.c_uint64 * 27)(), (ctypes.c_uint64 * 27)()  # as in system_calls, 16 = rip
    libc.ptrace(24, pid, None, None)
    os.waitpid(pid, 0)
    libc.ptrace(12, pid, None, ctypes.cast(then, ctypes.c_void_p))
    libc.ptrace(12, pid, None, ctypes.cast(now, ctypes.c_void_p))
    first = int(pathlib.Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[44])
    now[15], now[14] = 12, first + more  # brk
    libc.ptrace(13, pid, None, ctypes.cast(now, ctypes.c_void_p))
    libc.ptrace(24, pid, None, None)
    os.waitpid(pid, 0)
    libc.ptrace(12, pid, None, ctypes.cast(now, ctypes.c_void_p))
    then[16], then[10], then[15] = then[16] - 2, then[15], 2**64 - 1  # back onto the instruction `syscall`
    libc.ptrace(13, pid, None, ctypes.cast(then, ctypes.c_void_p))
    return first if now[10] == first + more else 0


def system_calls(exe: pathlib.Path, td: pathlib.Path, answer: tuple[int, int, int] | None = None, word: int = 0, ends: list | None = None, more: int = 0):
    """Run `exe` as a ptrace tracee: (status, stderr, [(number, first four arguments)]). answer = (number, k, value): the
    k-th call of that number, from 1, is not made and gives `value`. word: at each call open_end of it goes into `ends`. more: grow_break
    in front of the first call, its answer goes into `ends`."""
    import array
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
    libc.ptrace.restype = ctypes.c_long
    regs = (ctypes.c_uint64 * 27)()  # user_regs_struct: 10 rax, 15 orig_rax, 14 rdi, 13 rsi, 12 rdx, 7 r10
    err = td / "start.err"
    with err.open("wb") as sink:
        child = start_child([str(exe)], popen=True, stdout=subprocess.DEVNULL, stderr=sink, preexec_fn=lambda: libc.ptrace(0, 0, None, None))
    pid, calls, entry, hit, seen = child.pid, [], False, False, 0
    os.waitpid(pid, 0)
    libc.ptrace(0x4200, pid, None, ctypes.c_void_p(0x100001))  # PTRACE_O_TRACESYSGOOD, PTRACE_O_EXITKILL
    signal = 0
    if more:
        ends.append(grow_break(libc, pid, more))
    while True:
        libc.ptrace(24, pid, None, ctypes.c_void_p(signal))  # PTRACE_SYSCALL
        _, status = os.waitpid(pid, 0)
        signal = 0
        if os.WIFEXITED(status) or os.WIFSIGNALED(status):
            child.returncode = os.waitstatus_to_exitcode(status)
            return child.returncode, err.read_bytes(), calls
        if os.WSTOPSIG(status) != 0x85:
            signal = os.WSTOPSIG(status)
            continue
        libc.ptrace(12, pid, None, ctypes.cast(regs, ctypes.c_void_p))  # PTRACE_GETREGS
        entry = not entry
        if entry:
            if word:
                ends.append(open_end(pid, word))
            calls.append((regs[15], regs[14], regs[13], regs[12], regs[7]))
            if len(calls) == 1000:  # a program that asks again and again: the status is -9
                child.kill()
            seen += answer is not None and regs[15] == answer[0]
            hit = answer is not None and regs[15] == answer[0] and seen == answer[1]
            if hit:
                regs[15] = 2**64 - 1
        elif hit:
            regs[10] = answer[2] % 2**64
        if hit:
            libc.ptrace(13, pid, None, ctypes.cast(regs, ctypes.c_void_p))  # PTRACE_SETREGS
            hit = entry


def start_steps(kind: str, arena: int, sizes: list[int]) -> list[int]:
    """The open part of the heap after each step while blocks of these sizes are taken: at least 4 KiB behind the cursor,
    up to a border of 2^n bytes, n = the highest bit of an eighth of the cursor and at least 21."""
    ends, cursor = [], 0
    for size in sizes:
        if kind in ("list", "bounded") and size > 1024:  # the free-list runtime rounds up to an eighth of the power of two
            eighth = 1 << ((size - 1).bit_length() - 4)
            size = -(-size // eighth) * eighth
        cursor += size + 8
        if not ends or cursor + 4104 > ends[-1]:
            step = 1 << max(21, (cursor // 8).bit_length() - 1)
            ends.append(min(-(-(cursor + 4104) // step) * step, arena))
    return ends


def start_rows(build, td: pathlib.Path, verdict) -> None:
    """build(kind, source) -> image of kind bump, ret0, list (default layout) or bounded; verdict(ok, name, detail)."""
    def image(name: str, body: str) -> pathlib.Path:
        exe = td / f"start_{kind}_{name}.elf"
        exe.write_bytes(build(kind, start_program(kind, body)))
        exe.chmod(0o755)
        return exe

    for kind in ("bump", "ret0", "list", "bounded"):
        arena, size, gap = BOUNDED_LAYOUT if kind == "bounded" else (1 << 30, 1 << 32, 4096)
        heap, stack = HEAP, HEAP + arena + gap
        more = 4096 * (kind in ("bump", "ret0"))  # the words of the bump allocator stand behind the stack
        total = stack + size + more - heap
        no = (f"error: cannot reserve {(total - more + 1048575) >> 20} MiB of memory" + ("" if kind == "bounded" else
              "; build the program with --native-profile bounded to need 1153 MiB") + "\n").encode()
        exe = image("", START_FILL)
        start = [(_MMAP, heap, total, 0, 0x104022), (_MPROTECT, stack, size + more, 3), (_MADVISE, stack, size - (64 << 20), 16),
                 (_MPROTECT, heap, 4096, 3)] + [(_MPROTECT, heap + arena - 4096, 4096, 3)] * (not more)
        steps = [(_MPROTECT, heap, end, 3) for end in start_steps(kind, arena, [64] + START_BLOCKS * [8000000])]

        def look(name: str, answer, want_rc: int, want_err: bytes, want_calls: list) -> None:
            rc, err, calls = system_calls(exe, td, answer)
            calls = [c[:len(w)] for c, w in zip(calls, want_calls + [(0,)] * len(calls))][:len(want_calls) + 1]
            last = calls.pop() if len(calls) > len(want_calls) else None
            at = next((k for k, w in enumerate(want_calls) if k >= len(calls) or calls[k] != w), None)
            ends = last is not None and last[0] == (_WRITE if want_err else _EXIT)
            detail = f"status {rc} {err[:60]!r} (want {want_rc} {want_err[:60]!r}), {len(want_calls)} calls of the system"
            if at is not None:
                detail += f"; call {at + 1} is {calls[at] if at < len(calls) else None}, want {want_calls[at]}"
            elif not ends:
                detail += f"; then call {last}, want the {'line' if want_err else 'end'}"
            verdict((rc, err) == (want_rc, want_err) and at is None and ends, f"start/{kind}/{name}", detail)

        look("calls", None, 5, b"", start + steps)
        look("no_range", (_MMAP, 1, -12), 70, no, start[:1])
        look("other_place", (_MMAP, 1, 0x7F00_0000_0000), 70, no, start[:1])
        look("no_stack", (_MPROTECT, 1, -12), 70, no, start[:2])
        look("no_core_mark", (_MADVISE, 1, -22), 5, b"", start + steps)
        look("no_page", (_MPROTECT, 2, -12), 70, no, start[:4])
        if not more:
            look("no_state", (_MPROTECT, 3, -12), 70, no, start)
        at = len(start) - 1 + 2  # the second step of the heap, counted in calls of mprotect
        look("no_step", (_MPROTECT, at - 1, -12), *((9, b"") if kind == "ret0" else (70, FULL_DIAG)), start + steps[:2])
        # What the row kernels believe: at each call of the system the word of the open end names open memory alone, 4 KiB less than there is,
        # and the rows are right, also when a step of the heap is refused and the program goes on.
        word, plain = (stack + size if more else heap + arena - 4096 + 528), exe
        exe = image("rows", START_ROWS)
        there = all(k in exe.read_bytes() for k in KERNELS)
        for name, k in (("rows", 0), ("rows_no_step", at - 1)):
            ends: list = []
            rc, err, calls = system_calls(exe, td, (_MPROTECT, k, -12) if k else None, word, ends)
            want = (5, b"") if not k else (21, b"") if kind == "ret0" else (70, FULL_DIAG)
            wrong = [(hex(a), hex(b)) for a, b in ends[len(start):] if a + 4096 != b and a != HEAP + 8]
            moved = len({a for a, _ in ends})
            verdict((rc, err) == want and not wrong and there and moved > (1 if k else 2), f"start/{kind}/{name}",
                    f"status {rc} {err[:60]!r} (want {want[0]} {want[1]!r}); the word says {wrong[:2]} for the open end" if wrong else
                    f"status {rc} {err[:60]!r} (want {want[0]} {want[1]!r}), the word is right at each of {len(ends)} calls, {moved} places, {'both kernels' if there else 'NO KERNEL'}")
        exe = image("args", START_ARGS)
        r = start_child([str(exe), "b", "c"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
        verdict((r.returncode, r.stderr) == (132, b""), f"start/{kind}/args", f"status {r.returncode} {r.stderr[:60]!r} (want 132: three arguments, b and c)")
        exe = plain
        runs = (("little", START_LITTLE, 5, b""), ("ahead", START_AHEAD, 5, b""), ("last", START_LAST, 5, b""),
                ("over", START_OVER, *((9, b"") if kind == "ret0" else (70, FULL_DIAG))))
        for name, body, want_rc, want_err in runs if more else runs[:1]:  # alloc_rt_harness.c has the edges of the free-list runtime
            exe = image(name, body)
            # little: the system counts the stack and 16 MiB, as strict counting does; what is only reserved is free
            limit = (lambda n=size + (16 << 20): resource.setrlimit(resource.RLIMIT_DATA, (n, n))) if name == "little" else None
            r = start_child([str(exe)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, preexec_fn=limit)
            verdict((r.returncode, r.stderr) == (want_rc, want_err), f"start/{kind}/{name}", f"status {r.returncode} {r.stderr[:60]!r} (want {want_rc} {want_err[:60]!r})")

    # The loader and the libraries of an image with an import run in front of the start. An empty load segment behind the stack keeps the
    # break of the process, where they take memory, out of the range that the start reserves.
    exe = td / "start_import.elf"
    exe.write_bytes(build("import", START_IMPORT))
    exe.chmod(0o755)
    for name, more in (("plain", 4096), ("break", 64 << 20)):
        first: list = []
        rc, err, _ = system_calls(exe, td, ends=first, more=more)
        verdict((rc, err) == (9, b"") and first[0] != 0, f"start/import/{name}",
                f"status {rc} {err[:60]!r} (want 9 b''), {more >> 10} KiB from the break at {first[0]:#x} in front of the start")


def main() -> int:
    if not _FROZEN.exists():
        print(f"BLOCKED: frozen bootstrap seed {_FROZEN} not found.")
        return 2
    stdin_image = build_grown_stdin()
    print(f"[arena-growth smoke] grown seed={len(stdin_image)}B "
          f"(+{GROWTH_FNS} synthetic fns; pre-fix cliff was 7)")
    try:
        stage1 = run_elf(_FROZEN, stdin_image, "frozen stage0 (grown-source compile)")
        with tempfile.TemporaryDirectory() as td:
            p1 = pathlib.Path(td) / "stage1.elf"
            p1.write_bytes(stage1)
            p1.chmod(p1.stat().st_mode | stat.S_IEXEC)
            stage2 = run_elf(p1, stdin_image, "grown stage1 (self-recompile)")
    except RuntimeError as e:
        print(f"  FAIL  {e}")
        return 1
    h1 = hashlib.sha256(stage1).hexdigest()
    h2 = hashlib.sha256(stage2).hexdigest()
    print(f"  stage1 (frozen stage0 on grown source): {len(stage1)}B sha256={h1}")
    print(f"  stage2 (grown stage1 self-recompile):   {len(stage2)}B sha256={h2}")
    if stage1 != stage2:
        print("  FAIL  grown-source loop did NOT converge (stage1 != stage2).")
        return 1
    print(f"  PASS  frozen stage0 self-compiles +{GROWTH_FNS}-fn grown source with "
          f"NO arena-guard SIGILL, and the grown compiler converges "
          f"(stage1 == stage2 byte-identical, {len(stage1)}B).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
