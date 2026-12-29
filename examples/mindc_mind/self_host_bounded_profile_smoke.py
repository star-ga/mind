"""Bounded native memory profile gate: the compiler seed AND its programs load
and run under RLIMIT_AS = 2 GiB.

The default native layout reserves a 1 GiB arena and a 4 GiB stack (5,371,158,528
page-rounded load bytes), so neither the frozen seed nor any image it emits can
even be exec'd under a 2 GiB address-space limit. The bounded profile is the
same compiler emitting a 768 MiB arena + 1 MiB unmapped guard + 384 MiB stack,
selected by the v2 stdin header (selfhost_driver.mind / `nb_layout_check`) or by
`mindc build --backend native --native-profile bounded`.

Checks, in order (each prints PASS/FAIL; any FAIL exits 1):
  1. pin       testdata/selfhost_loop_bounded/{stage1.elf,MANIFEST.txt} agree
  2. layout    the pinned seed's arena/stack PT_LOADs are exactly the bounded layout
  3. derive    the frozen DEFAULT seed, given the v2 header, emits the pinned
               bounded seed byte-identically (one source, one compiler)
  4. loop      under prlimit AS=2 GiB, in the layout in which the compiler builds itself
               (SELF_BUILD_LAYOUT, 512 MiB of stack: the user's 384 MiB do not hold its
               source): the frozen default seed's image -> stage1 -> stage2, all equal, and
               stage2 with the user's layout header -> the pinned bounded seed
     budget    in both layouts a program at the end of the token budget builds and one
               behind it is refused by name (the stack rule: to the token); the count of
               the compiler's own tokens is its lexer's, to the token; the gauge is red when
               that source leaves less than 10 percent of the self-build budget free
  5. consumer  under AS=2 GiB + CPU cap: minimal `return 42` and the 8-case
               scalar harness over 4 candidates (3 pass, 1 wrong answer refuses)
  6. refusals  address-space exhaustion -> exit 70 + diagnostic; the fill_0..fill_4
               arena-end boundary grows into the overflow region and returns 7;
               unbounded recursion -> stack guard SIGSEGV; malformed layout request -> exit 64+reason + diagnostic;
               the DEFAULT seed under the cap still dies (the original blocker)
  7. bridge    (when MINDC_BIN is set) `mindc build --backend native
               --native-profile bounded` under AS=2 GiB builds a runnable artifact

Wall time, peak child RSS and the oom_kill delta of our own cgroup are printed.

Modes:
  (no flag)  verify (all checks above)
  --bless    derive the bounded seed from the frozen default seed (check 3's
             output), require the loop of check 4 under the cap, and publish
             stage1.elf + MANIFEST.txt; then verify.
  --stack-rows [--compiler ELF] [--self-only]
             the stack-budget rows (stack_rows below): the bounded compiler of
             this tree (or ELF), and for the compiler's own source the one in the
             self-build layout, runs as a ptrace tracee and its stack high-water
             must stay inside the budget nb_stack_short gives the program.
             --self-only stops after the self-compile rows.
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
import time

_HERE = pathlib.Path(__file__).parent.resolve()
_REPO = _HERE.parents[1]
sys.path.insert(0, str(_HERE))
from self_host_loop_smoke import build_seed, is_static_elf  # noqa: E402
from _selfhost_sources import (BOUNDED_LAYOUT, DRIVER, SELF_BUILD_LAYOUT, compiler_feed, core_limit_argv, self_mode_image,  # noqa: E402
                               start_child)

AS_CAP = 2 * 1024**3
CPU_CAP_S = 12  # consumer compiles and runs (the evaluator's child CPU ceiling)
SELF_CPU_CAP_S = 600  # one whole self-compile (~70 s CPU measured)
LAYOUT_MAGIC = int.from_bytes(b"MINDLAY\x01", "little")
ARENA_ADDR = 0x100_0000
BOUNDED = BOUNDED_LAYOUT  # the user's profile: arena, stack, guard
DEFAULT_SEED = _HERE / "testdata" / "selfhost_loop" / "stage1.elf"
BOUNDED_DIR = _HERE / "testdata" / "selfhost_loop_bounded"
BOUNDED_SEED = BOUNDED_DIR / "stage1.elf"
BOUNDED_MANIFEST = BOUNDED_DIR / "MANIFEST.txt"
CONSUMER_HARNESS = """\
// Fixed finite scalar correctness cases (consumer evaluator shape).
fn main() -> i64 {
    if candidate(0 - 100) != 9801 { return 1; }
    if candidate(0 - 2) != 1 { return 1; }
    if candidate(0 - 1) != 0 { return 1; }
    if candidate(0) != 1 { return 1; }
    if candidate(1) != 4 { return 1; }
    if candidate(2) != 9 { return 1; }
    if candidate(17) != 324 { return 1; }
    if candidate(100) != 10201 { return 1; }
    return 0;
}
"""
CANDIDATES = {
    "baseline": ("fn add_one(x: i64) -> i64 { return x + 1; }\n"
                 "fn candidate(x: i64) -> i64 {\n"
                 "    let y: i64 = add_one(x);\n    return y * y;\n}\n", 0),
    "keep": ("fn candidate(x: i64) -> i64 {\n"
             "    let y: i64 = x + 1;\n    return y * y;\n}\n", 0),
    "discard": ("fn add_one(x: i64) -> i64 { return x + 1; }\n"
                "fn square(x: i64) -> i64 { return x * x; }\n"
                "fn candidate(x: i64) -> i64 { return square(add_one(x)); }\n", 0),
    "wrong": ("fn candidate(x: i64) -> i64 { return 0; }\n", 1),
}
FILL_DIAG = b"error: native arena exhausted\n"
FAILS: list[str] = []


def fill_source(k: int) -> bytes:
    """Fill the bounded arena to 8*k bytes short of its end, then alloc(0) and
    alloc(8). The arena's first 8 bytes hold the bump cursor; each block is an
    8-byte header + its rounded payload."""
    first = BOUNDED[0] - 16 - 8 * k
    return (f"fn main() -> i64 {{\n"
            f"    let a: i64 = __mind_alloc({first});\n"
            f"    let b: i64 = __mind_alloc(0);\n"
            f"    let c: i64 = __mind_alloc(8);\n"
            f"    __mind_store_i64(c, 7);\n"
            f"    return __mind_load_i64(c);\n"
            f"}}\n").encode()


def report(ok: bool, name: str, detail: str) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILS.append(name)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def oom_kills(proc: pathlib.Path = pathlib.Path("/proc/self/cgroup"),
              mount: pathlib.Path = pathlib.Path("/sys/fs/cgroup")) -> int | None:
    """OOM kills in the memory cgroup of this process, None when that cannot be read.

    Not /proc/vmstat: its counter is of the whole host, so in a container a kill
    of another tenant would turn this gate red. The kernel charges a process to
    the nearest cgroup that has the memory controller, going up from its own.
    """
    try:
        own = next(row[3:] for row in proc.read_text().splitlines() if row.startswith("0::"))
        parts = pathlib.PurePosixPath(own).parts[1:]
        if ".." in parts:  # outside of this cgroup namespace
            return None
        files = [mount.joinpath(*parts[:n], "memory.events") for n in range(len(parts), -1, -1)]
        events = next(f for f in files if f.is_file()).read_text()
        return next(int(row.split()[1]) for row in events.splitlines() if row.startswith("oom_kill "))
    except (OSError, StopIteration, ValueError):
        return None


def oom_verdict(before: int | None, after: int | None) -> tuple[bool, str]:
    if before is None or after is None:
        return False, "not proven: the memory.events of our own cgroup cannot be read"
    return after == before, f"oom_kill of our own cgroup {before} -> {after}"


def v2_header(layout=BOUNDED) -> bytes:
    return struct.pack("<qqqq", LAYOUT_MAGIC, *layout)


def user_image(user: bytes, layout=BOUNDED) -> bytes:
    """[v2 hdr][user_lo][src_len][std ++ user] with the seeded std blob."""
    combined, _, user_lo = build_seed()
    std = combined[:user_lo]
    comb = std + user
    hdr = v2_header(layout) if layout else b""
    return hdr + struct.pack("<qq", len(std), len(comb)) + comb


def rw_loads(elf: bytes) -> list[tuple[int, int]]:
    phoff = struct.unpack_from("<Q", elf, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", elf, 54)
    out = []
    for i in range(phnum):
        ptype, flags, _, vaddr, _, _, memsz, _ = struct.unpack_from(
            "<IIQQQQQQ", elf, phoff + i * phentsize)
        if ptype == 1 and flags & 2:
            out.append((vaddr, memsz))
    return out


def want_segments(layout=BOUNDED) -> list[tuple[int, int]]:
    arena, stack, guard = layout
    return [(ARENA_ADDR, arena), (ARENA_ADDR + arena + guard, stack)]


def capped(argv, stdin: bytes, *, cap=True, cpu=CPU_CAP_S, timeout=300):
    """Run under RLIMIT_AS=2 GiB + RLIMIT_CPU=`cpu` s; returns
    (rc, out, err, wall, peak_child_rss_kib)."""
    def limit() -> None:
        if cap:
            resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    t0 = time.monotonic()
    r = start_child(argv, stdin, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, timeout=timeout, preexec_fn=limit)
    wall = time.monotonic() - t0
    return r.returncode, r.stdout, r.stderr, wall, resource.getrusage(
        resource.RUSAGE_CHILDREN).ru_maxrss


def write_exec(d: pathlib.Path, name: str, data: bytes) -> pathlib.Path:
    p = d / name
    p.write_bytes(data)
    p.chmod(0o755)
    return p


def derive_from_default(stdin_v2: bytes) -> bytes:
    """Frozen DEFAULT seed + v2 header -> bounded compiler (uncapped: the
    default seed itself reserves 5 GiB)."""
    rc, out, err, wall, _ = capped([str(DEFAULT_SEED)], self_mode_image(stdin_v2, DEFAULT_SEED), cap=False)
    if rc != 0 or not is_static_elf(out):
        raise RuntimeError(f"default seed exited {rc}, {len(out)}B, err={err[:200]!r}")
    print(f"        derive: {len(out)} B in {wall:.1f}s sha256={sha(out)}")
    return out


def loop(stdin_v1: bytes, td: pathlib.Path) -> tuple[bool, list[bytes], pathlib.Path]:
    """(the first three images are equal, [the default seed's image, stage1, stage2, the bounded compiler], stage2's file).
    The frozen default seed emits the compiler in the self-build layout; under the cap it builds itself two times,
    then stage2 emits the compiler in the user's layout."""
    stages = [derive_from_default(v2_header(SELF_BUILD_LAYOUT) + stdin_v1)]
    exe = write_exec(td, "self0.elf", stages[0])
    for k, layout in ((1, SELF_BUILD_LAYOUT), (2, SELF_BUILD_LAYOUT), (3, BOUNDED)):
        rc, out, err, wall, rss = capped([str(exe)], self_mode_image(v2_header(layout) + stdin_v1, exe), cpu=SELF_CPU_CAP_S)
        print(f"        stage{k}: rc={rc} {len(out)} B wall={wall:.1f}s "
              f"peak_child_rss={rss} KiB sha256={sha(out)[:16]}")
        if rc != 0 or not is_static_elf(out):
            raise RuntimeError(f"stage{k} exited {rc} under AS cap: {err[:200]!r}")
        stages.append(out)
        exe = write_exec(td, f"stage{k}.elf", out)
    return stages[0] == stages[1] == stages[2], stages, td / "stage2.elf"


def manifest_text(seed: bytes, receipt: dict[str, str]) -> str:
    lines = [
        "# Frozen BOUNDED-profile self-host compiler seed: the pure-MIND compiler",
        "# emitted with an explicit layout (arena/stack/guard below), so it and every",
        "# image it emits load under RLIMIT_AS = 2 GiB. Derived from the frozen",
        "# default seed (testdata/selfhost_loop/stage1.elf) with the v2 header. Under the",
        "# cap the compiler in its self-build layout builds itself (stage1==stage2) and",
        "# then emits this seed.",
        "# published-by\tself_host_bounded_profile_smoke.py --bless",
        "#",
    ]
    lines += [f"# {k}\t{v}" for k, v in receipt.items()]
    lines += ["#", "# name\tsize_bytes\tsha256", f"stage1.elf\t{len(seed)}\t{sha(seed)}"]
    return "\n".join(lines) + "\n"


def bless(stdin_v1: bytes, combined: bytes) -> int:
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        s1 = derive_from_default(v2_header() + stdin_v1)
        same, stages, _ = loop(stdin_v1, td)
        if not same or stages[3] != s1:
            raise SystemExit("BLOCKED: the self-build is not a fixed point under the cap, or does not emit the derived seed")
    if BOUNDED_SEED.exists() and BOUNDED_SEED.read_bytes() == s1:
        print("BLOCKED: --bless would republish the current bounded seed unchanged; "
              "nothing written.")
        return 2
    BOUNDED_DIR.mkdir(exist_ok=True)
    receipt = {
        "derived_from_seed_sha256": sha(DEFAULT_SEED.read_bytes()),
        "combined_source_sha256": sha(combined),
        "combined_source_bytes": str(len(combined)),
        "layout_arena_bytes": str(BOUNDED[0]),
        "layout_stack_bytes": str(BOUNDED[1]),
        "layout_guard_bytes": str(BOUNDED[2]),
        "stage1_sha256": sha(s1),
        "self_build_stage1_sha256": sha(stages[1]),
        "self_build_stage2_sha256": sha(stages[2]),
    }
    BOUNDED_SEED.write_bytes(s1)
    BOUNDED_SEED.chmod(0o755)
    BOUNDED_MANIFEST.write_text(manifest_text(s1, receipt))
    print(f"  BLESSED  {BOUNDED_SEED.relative_to(_REPO)} sha256={sha(s1)}")
    return 0

# ---- stack-budget rows (--stack-rows) --------------------------------------
# The budget constants are read from the part that owns them (one source).
STACK_PART = _HERE / "nb_stack_budget.mind"
# The lexer's token rules (nb_lex_main.mind scan_one): blanks and `//` comments are
# no token; an identifier, a number, a two-byte operator, a char literal and a
# string literal are one token each; any other byte is one token.
_TOKEN = re.compile(
    rb"[ \t\r\n]+|//[^\n]*|([A-Za-z_][A-Za-z0-9_]*|[0-9][0-9_]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    rb"|->|==|<=|>=|!=|<<|>>|&&|\|\||'\\.'|'[^'\\]'|\"(?:\\.|[^\"\\])*\"|.)", re.S)
STACK_SLACK = 2000  # tokens kept between a row and the limit (the Python count is a model of the lexer)
RECURSIVE_WALK = """\
pub fn const_find_from(toks: Vec, buf: i64, pos: i64, nlo: i64, nhi: i64) -> i64 {
    if at_eof(toks, pos) == 1 {
        return 0 - 1;
    }
    if tok_kind(toks, pos) == tk_ident() {
        if is_const_kw(buf, tok_lo(toks, pos), tok_hi(toks, pos)) == 1 {
            if tok_kind(toks, pos + 1) == tk_ident() {
                if tok_kind(toks, pos + 2) == tk_colon() {
                    if span_bytes_equal(buf, nlo, nhi, tok_lo(toks, pos + 1), tok_hi(toks, pos + 1)) == 1 {
                        return pos + 1;
                    }
                }
            }
        }
    }
    const_find_from(toks, buf, pos + 1, nlo, nhi)
}
"""


def stack_consts() -> dict[str, int]:
    """The constants of the token budget (nb_stack_budget.mind, the arena reserve of main.mind) by name."""
    text = STACK_PART.read_text() + (_HERE / "main.mind").read_text()
    return {name: int(re.search(rf"pub fn nb_{name}\(\) -> i64 \{{\n +(\d+)\n\}}", text).group(1))
            for name in ("stack_tok_bytes", "stack_len_bytes", "stack_base", "user_tok_bytes", "std_tok_bytes",
                         "arena_tok_bytes", "arena_reserve")}


def token_stats(src: bytes) -> tuple[int, int]:
    """(tokens incl. EOF, longest token in budget units: bytes, a string literal's / 8)."""
    count, longest = 1, 0
    for m in _TOKEN.finditer(src):
        tok = m.group(1)
        if tok is not None:
            count += 1
            longest = max(longest, len(tok) // 8 if tok[:1] == b'"' and len(tok) > 1 else len(tok))
    return count, longest


def std_share(layout=BOUNDED) -> int:
    """Stack bytes that a compiler of `layout` keeps for the std text in front (nb_std_stack_share)."""
    return (layout[1] - stack_consts()["stack_base"]) // 20


def std_token_budget(std: bytes) -> tuple[int, int]:
    """(tokens of the std text, the most tokens that its own part of the bounded stack holds)."""
    c = stack_consts()
    count, longest = token_stats(std)
    return count - 1, (std_share() - longest * c["stack_len_bytes"]) // c["std_tok_bytes"]


def stack_budget(src: bytes, lo: int, layout=BOUNDED) -> tuple[int, int]:
    """(tokens, stack bytes nb_stack_short budgets for the std text src[:lo] and the user text src[lo:]):
    the bound a row measures against."""
    c = stack_consts()
    count, longest = token_stats(src[lo:])
    return token_stats(src)[0], (c["stack_base"] + std_share(layout) + count * c["user_tok_bytes"]
                                 + longest * c["stack_len_bytes"])


def stack_token_limit(longest: int = 8, std: bool = True, layout=BOUNDED) -> int:
    """Most user tokens (incl. EOF) that the stack of `layout` admits; std False: with no std text in front."""
    c = stack_consts()
    room = layout[1] - c["stack_base"] - longest * c["stack_len_bytes"]
    if std:
        return (room - std_share(layout)) // c["user_tok_bytes"]
    return room // c["stack_tok_bytes"]


ARENA_HEAD = 1 << 20  # above the arena bytes that the driver takes before the lexer, beside the source (measured: 240 to 270,352)
GAUGE_FREE = 10  # percent of the token budget that the compiler's own source leaves free, at the least


def token_limit(layout, src_bytes: int, longest: int, head: int = ARENA_HEAD) -> tuple[int, str]:
    """(most user tokens that a compiler of `layout` admits for a text of src_bytes, std text included, and the words of the
    refusal behind it): the smaller of the stack rule, exact, and of the arena rule (nb_tokens_short; the text lies in the
    arena), which is exact but for `head`: one token for each 512 bytes."""
    c = stack_consts()
    stack = stack_token_limit(longest, True, layout)
    arena = (layout[0] - c["arena_reserve"] - head - src_bytes) // c["arena_tok_bytes"]
    return (arena, "memory (arena) budget") if arena < stack else (stack, "stack budget")


def gauge(count: int, limit: int) -> bool:
    """True while `count` tokens leave at least GAUGE_FREE percent of `limit` free."""
    return count * 100 <= limit * (100 - GAUGE_FREE)


def budget_rows(builder: pathlib.Path, combined: bytes, user_lo: int, td: pathlib.Path) -> None:
    """The edge of the token budget in the user's and in the self-build layout, the count of the compiler's own tokens
    against its lexer, and the gauge on that count."""
    from _cf_giant import border_program

    def edge(name: str, exe: pathlib.Path, tokens: int, words: str) -> None:
        """`words` "": the border program of `tokens` tokens builds and runs; else it is refused with these words."""
        rc, out, err, _, _ = capped([str(exe)], user_image(border_program(tokens).encode()))
        said = err.decode(errors="replace").strip()[-150:]
        ran = capped([str(write_exec(td, "edge.elf", out))], b"")[0] if out.startswith(b"\x7fELF") else None
        ok = rc == 3 and out == b"" and f"program exceeds the native compiler's {words}" in said if words else (rc, ran) == (0, 7)
        report(ok, name, f"{tokens} user tokens: rc={rc} program exit={ran} (want {'3, ' + words if words else '0 and 7'}) {said}")

    for name, exe, layout in (("user", BOUNDED_SEED, BOUNDED), ("self-build", builder, SELF_BUILD_LAYOUT)):
        size = user_lo + len(border_program(stack_token_limit(6, True, layout)))  # `return` is the longest token
        last = token_limit(layout, size, 6)[0]
        edge(f"budget/{name}/last", exe, last, "")
        first, words = token_limit(layout, user_lo + len(border_program(last)), 6, 0)
        edge(f"budget/{name}/refused", exe, first + 1, words)

    # The count of token_stats is the lexer's: each half of the compiler's own source, filled with `;` items up to the exact
    # edge of the user's stack rule, stops behind the budget (at a bracket with no partner), and one item more at the budget.
    count, longest = token_stats(combined[user_lo:])
    cut = combined.index(b"\npub fn ", (user_lo + len(combined)) // 2)
    for name, part in (("first", combined[user_lo:cut]), ("second", combined[cut:])):
        text = combined[:user_lo] + part + b"\n{"
        have, most = token_stats(text[user_lo:])
        fill = stack_token_limit(most) - have
        said = []
        for more in (0, 1):
            src = text + b";" * (fill + more)
            rc, out, err, _, _ = capped([str(BOUNDED_SEED)], self_mode_image(
                v2_header() + struct.pack("<qq", user_lo, len(src)) + src, BOUNDED_SEED))
            said.append((rc, len(out), "budget" in err.decode(errors="replace")))
        report(fill > 0 and said == [(3, 0, False), (3, 0, True)], f"budget/count/{name}-half",
               f"{have - 2} tokens of the source + {fill} `;`, then one more: (rc, bytes, a budget is named) {said}")

    limit, words = token_limit(SELF_BUILD_LAYOUT, len(combined), longest)
    report(gauge(count, limit), "gauge", f"the compiler's own source has {count} user tokens, the {words} of the self-build "
           f"layout holds {limit}: {100 - 100 * count / limit:.1f} percent free (red under {GAUGE_FREE})")
    small, _ = token_limit(BOUNDED, len(combined), longest)
    report(not gauge(count, small), "gauge/planted", f"the smaller stack of the user's layout ({small} tokens) turns the gauge red")


def traced(compiler: pathlib.Path, image: bytes, td: pathlib.Path, name: str):
    """Run `compiler` on `image` as a ptrace tracee under the AS/CPU caps. Returns
    (rc, stdout, stderr, high_water): high_water = stack top - the lowest non-zero
    word of the stack PT_LOAD (zero-fill, never unmapped), read at the exit stop
    or at a fatal signal stop."""
    import array
    import ctypes
    elf = compiler.read_bytes()[:4096]
    phoff = struct.unpack_from("<Q", elf, 32)[0]
    phnum = struct.unpack_from("<H", elf, 56)[0]
    loads = [(struct.unpack_from("<Q", elf, phoff + i * 56 + 16)[0], struct.unpack_from("<Q", elf, phoff + i * 56 + 40)[0])
             for i in range(phnum) if struct.unpack_from("<I", elf, phoff + i * 56)[0] == 1]
    va, size = max(loads)
    top = va + size
    inp, out, err = td / f"{name}.in", td / f"{name}.out", td / f"{name}.err"
    inp.write_bytes(image)
    libc = ctypes.CDLL(None, use_errno=True)
    libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
    libc.ptrace.restype = ctypes.c_long
    def tracee() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))
        resource.setrlimit(resource.RLIMIT_CPU, (SELF_CPU_CAP_S, SELF_CPU_CAP_S))
        libc.ptrace(0, 0, None, None)  # PTRACE_TRACEME
    fds = (os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o755),
           os.open(err, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644))
    try:
        child = start_child([str(compiler)], image, popen=True, stdout=fds[0], stderr=fds[1], preexec_fn=tracee)
    finally:
        for fd in fds:
            os.close(fd)
    pid = child.pid
    os.waitpid(pid, 0)
    libc.ptrace(0x4200, pid, None, ctypes.c_void_p(0x40))  # PTRACE_SETOPTIONS, PTRACE_O_TRACEEXIT

    def high_water() -> int:
        pm = os.open(f"/proc/{pid}/pagemap", os.O_RDONLY)
        mem = os.open(f"/proc/{pid}/mem", os.O_RDONLY)
        try:
            pages, chunk = size >> 12, 1 << 15
            for first in range(0, pages, chunk):
                entries = array.array("Q")
                entries.frombytes(os.pread(pm, 8 * min(chunk, pages - first), ((va >> 12) + first) * 8))
                for k, entry in enumerate(entries):
                    if entry >> 62:  # present or swapped
                        page = va + ((first + k) << 12)
                        words = array.array("Q")
                        words.frombytes(os.pread(mem, 4096, page))
                        used = [j for j, word in enumerate(words) if word]
                        if used:
                            return top - (page + used[0] * 8)
            return 0
        finally:
            os.close(pm)
            os.close(mem)

    hw, rc = None, None
    libc.ptrace(7, pid, None, None)  # PTRACE_CONT
    while True:
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status):
            rc = os.WEXITSTATUS(status)
            break
        if os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
            break
        sig = os.WSTOPSIG(status)
        exit_stop = (status >> 16) == 6
        if (exit_stop or sig != 5) and hw is None:
            hw = high_water()
        libc.ptrace(7, pid, None, ctypes.c_void_p(0 if exit_stop or sig == 5 else sig))
    child.returncode = rc  # reaped above: Popen's cleanup must not poll the pid again
    return rc, out.read_bytes(), err.read_bytes(), hw or 0


def grown_source(combined: bytes, user_lo: int) -> bytes:
    """The compiler with 25% more functions: every 4th `pub fn` of its library
    again under a new name, placed before the driver."""
    at = combined.rfind((_REPO / DRIVER).read_bytes())
    if at <= user_lo:
        raise RuntimeError("driver source not found at the end of the compiler stream")
    fns = re.findall(r"(?ms)^(pub fn (\w+)\(.*?^}\n)", combined[user_lo:at].decode())
    extra = "".join(body.replace(f"pub fn {name}(", f"pub fn {name}_g25x(", 1)
                    for i, (body, name) in enumerate(fns) if i % 4 == 0 and name != "main")
    return combined[:at] + extra.encode() + b"\n" + combined[at:]


def mutant_source(combined: bytes, kind: str) -> bytes:
    """`recursive-walk`: const_find_from recurses once per token again.
    `no-precheck`: nb_stack_short admits everything and the lexer cap is off."""
    text = combined.decode()

    def swap(name: str, body: str | None, new: str | None = None) -> None:
        nonlocal text
        heads = [m.start() for m in re.finditer(rf"(?m)^pub fn {name}\(", text)]
        if len(heads) != 1:
            raise RuntimeError(f"{name}: {len(heads)} definitions")
        end = text.index("\n}\n", heads[0]) + 3
        head = text[heads[0]:text.index("\n", heads[0]) + 1]
        text = text[:heads[0]] + (new if new is not None else head + body + "}\n") + text[end:]

    if kind == "recursive-walk":
        swap("const_find_from", None, RECURSIVE_WALK)
    elif kind == "no-precheck":
        swap("nb_stack_short", "    0\n")
        swap("nb_stack_tok_cap", "    4611686018427387904\n")
    else:
        raise ValueError(kind)
    return text.encode()


def stack_rows(argv: list[str]) -> int:
    """Rows (each PASS/FAIL): the stack high-water of the compiler in the self-build layout on
      self          the whole compiler
      growth25      the compiler with 25% more functions
    and of the bounded compiler on
      limit-user    a program of USER functions STACK_SLACK tokens under the limit
      beyond        the same shape past the limit: refused rc 3, stack-budget diagnostic
      unknown-item  one unrecognized top-level item as long as the limit allows
      inert-attrs   stacked `#[inline]` lines on one fn, as many as the limit allows
      semis         top-level `;` items, as many as the limit allows
    must be > 0 and <= the budget nb_stack_short gives that program (base + the part of the
    std text + user tokens x per-token bytes + longest user token x per-unit bytes, constants
    read from nb_stack_budget.mind); the std text in front must fit its own part (std-text); and two mutants of the compiler source must each turn
    a row red: `recursive-walk` (growth25 passes its budget or dies) and
    `no-precheck` (the 4 MB identifier dies by a signal, not rc 3)."""
    from _cf_giant import long_token_program
    combined, stdin_v1, user_lo = build_seed()
    std = combined[:user_lo]
    std_tokens, std_most = std_token_budget(std)
    limit = stack_token_limit()
    print(f"stack-budget rows (stack={BOUNDED[1]} B, constants {stack_consts()}, limit {limit} user tokens, "
          f"std text {std_tokens} of {std_most} tokens)")
    report(std_tokens <= std_most, "stack/std-text", f"{std_tokens} tokens <= its own budget {std_most}")
    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        if "--compiler" in argv:
            compiler = pathlib.Path(argv[argv.index("--compiler") + 1]).resolve()
        else:
            compiler = write_exec(td, "compiler.elf", derive_from_default(v2_header() + stdin_v1))
        builder = write_exec(td, "builder.elf", derive_from_default(v2_header(SELF_BUILD_LAYOUT) + stdin_v1))

        def image(src: bytes, lo: int, layout=BOUNDED) -> bytes:
            return v2_header(layout) + struct.pack("<qq", lo, len(src)) + src

        def row(name: str, src: bytes, lo: int, want_rc: int | None, exe=compiler, run_to: int | None = None) -> tuple:
            tokens, budget = stack_budget(src, lo, SELF_BUILD_LAYOUT if exe == builder else BOUNDED)
            rc, out, err, hw = traced(exe, compiler_feed(image(src, lo), exe), td, name.replace("/", "_"))
            ok = rc >= 0 and 0 < hw <= budget and (want_rc is None or rc == want_rc)
            ran = None
            if ok and run_to is not None:
                ran = capped([str(write_exec(td, name.replace("/", "_") + ".elf", out))], b"")[0] if is_static_elf(out) else None
                ok = ran == run_to
            report(ok, name, f"{tokens} tokens: rc={rc} out={len(out)} B high-water={hw} B <= budget {budget} B"
                   + (f"; program exit={ran} (want {run_to})" if run_to is not None else "")
                   + (f" stderr={err[:80]!r}" if rc != 0 else ""))
            return rc, out, err, hw, budget

        self_rc, self_out, _, _, _ = row("stack/self", combined, user_lo, 0, exe=builder)
        report(is_static_elf(self_out), "stack/self-elf", f"the compiler emitted itself: {len(self_out)} B")
        if "--self-only" in argv:  # one leg: this tree's compiler source (a scratch tree with another std seed)
            print(f"FAIL ({len(FAILS)}): {', '.join(FAILS)}" if FAILS else "ALL PASS")
            return 1 if FAILS else 0
        grown = grown_source(combined, user_lo)
        row("stack/growth25", grown, user_lo, 0, exe=builder)

        def fns(count: int) -> bytes:
            return "".join(f"fn zq{k}() -> i64 {{ 0 }}\n" for k in range(count)).encode() + b"fn main() -> i64 { 7 }\n"

        room = limit - STACK_SLACK - 16
        row("stack/limit-user", std + fns(room // 9), user_lo, 0, run_to=7)
        over = std + fns((limit + STACK_SLACK) // 9 + 1)
        rc, out, err, hw = traced(compiler, image(over, user_lo), td, "beyond")
        report(rc == 3 and out == b"" and b"stack budget" in err, "stack/beyond",
               f"{token_stats(over)[0]} tokens: rc={rc} out={len(out)} B stderr={err[:80]!r}")
        main_fn = b"fn main() -> i64 { 7 }\n"
        row("stack/unknown-item", std + b"zq" + b" q" * (room - 2) + b";\n" + main_fn, user_lo, None)
        row("stack/inert-attrs", std + b"#[inline]\n" * (room // 4) + main_fn, user_lo, None)
        row("stack/semis", std + b";\n" * room + main_fn, user_lo, None)

        # Mutants: each must turn its row red (a row that cannot fail checks nothing).
        ident = long_token_program("ident", 4000000)[0].encode()
        rc, out, err, hw = traced(compiler, image(std + ident, user_lo), td, "ident4m")
        report(rc == 3 and out == b"" and b"stack budget" in err, "stack/long-token",
               f"4 MB identifier: rc={rc} stderr={err[:80]!r}")
        for kind in ("recursive-walk", "no-precheck"):
            layout = SELF_BUILD_LAYOUT if kind == "recursive-walk" else BOUNDED  # it compiles the grown source or a user program
            rc, out, err, _ = traced(builder, self_mode_image(image(mutant_source(combined, kind), user_lo, layout), builder), td,
                                "mutant_" + kind)
            if rc != 0 or not is_static_elf(out):
                report(False, f"stack/mutant-{kind}", f"the mutant compiler did not build: rc={rc} stderr={err[:120]!r}")
                continue
            bad = write_exec(td, f"mutant_{kind}.elf", out)
            if kind == "recursive-walk":
                tokens, budget = stack_budget(grown, user_lo, SELF_BUILD_LAYOUT)
                rc, out, err, hw = traced(bad, compiler_feed(image(grown, user_lo), bad), td, "mutant_walk_run")
                report(rc < 0 or hw > budget, f"stack/mutant-{kind}",
                       f"KILLED iff growth25 leaves its budget: rc={rc} high-water={hw} B, budget {budget} B")
            else:
                rc, out, err, hw = traced(bad, image(std + ident, user_lo), td, "mutant_ident_run")
                report(rc < 0, f"stack/mutant-{kind}",
                       f"KILLED iff the 4 MB identifier dies by a signal: rc={rc} high-water={hw} B")
    if FAILS:
        print(f"FAIL ({len(FAILS)}): {', '.join(FAILS)}")
        return 1
    print("ALL PASS")
    return 0


def main(argv: list[str]) -> int:
    if "--stack-rows" in argv:
        return stack_rows(argv)
    combined, stdin_v1, user_lo = build_seed()
    stdin_v2 = v2_header() + stdin_v1
    oom0 = oom_kills()
    t_start = time.monotonic()
    if "--bless" in argv and bless(stdin_v1, combined) != 0:
        return 2

    print("bounded native profile gate "
          f"(arena={BOUNDED[0]} stack={BOUNDED[1]} guard={BOUNDED[2]}, AS cap={AS_CAP})")
    if not BOUNDED_SEED.exists():
        print("  BLOCKED  no pinned bounded seed; run with --bless")
        return 2
    seed = BOUNDED_SEED.read_bytes()

    # 1. pin
    rows = [r.split("\t") for r in BOUNDED_MANIFEST.read_text().splitlines()
            if r and not r.startswith("#")]
    report(rows == [["stage1.elf", str(len(seed)), sha(seed)]], "pin",
           f"stage1.elf {len(seed)} B sha256={sha(seed)}")

    # 2. layout
    got = rw_loads(seed)
    report(got == want_segments(), "layout", f"rw PT_LOADs {got}")

    # 3. derive
    derived = derive_from_default(stdin_v2)
    report(derived == seed, "derive", "frozen default seed + v2 header == pinned bounded seed")

    with tempfile.TemporaryDirectory() as tdn:
        td = pathlib.Path(tdn)
        # 4. loop under the cap
        try:
            same, stages, builder = loop(stdin_v1, td)
            report(same, "loop", "the default seed's image == stage1 == stage2 in the self-build layout under RLIMIT_AS=2 GiB")
            report(stages[3] == seed, "loop/user-layout", "stage2 with the user's layout header == pinned bounded seed, same cap")
            budget_rows(builder, combined, user_lo, td)
        except RuntimeError as e:
            report(False, "loop", str(e))

        # 5. consumer programs under the cap
        def build_run(name: str, src: bytes, layout=BOUNDED, seed_path=BOUNDED_SEED):
            rc, out, err, wall, rss = capped([str(seed_path)], user_image(src, layout))
            if rc != 0 or not out.startswith(b"\x7fELF"):
                return rc, None, err, wall, rss
            exe = write_exec(td, name, out)
            return rc, exe, err, wall, rss

        rc, exe, err, wall, rss = build_run("ret42", b"fn main() -> i64 { return 42; }\n")
        run = capped([str(exe)], b"") if exe else (None,) * 5
        report(exe is not None and run[0] == 42 and rw_loads(exe.read_bytes()) == want_segments(),
               "consumer/minimal", f"compile rc={rc} wall={wall:.2f}s; run rc={run[0]}")
        for name, (cand, want_rc) in CANDIDATES.items():
            src = cand.encode() + b"\n" + CONSUMER_HARNESS.encode()
            rc, exe, err, wall, rss = build_run(name, src)
            run = capped([str(exe)], b"") if exe else (None,) * 5
            size = exe.stat().st_size if exe else 0
            report(exe is not None and run[0] == want_rc, f"consumer/{name}",
                   f"compile rc={rc} wall={wall:.2f}s elf={size} B; harness exit={run[0]} "
                   f"(want {want_rc})")

        # 6. refusals
        big = b"fn main() -> i64 {\n    let p: i64 = __mind_alloc(1500000000);\n    return 3;\n}\n"
        rc, exe, err, wall, rss = build_run("bigalloc", big)
        run = capped([str(exe)], b"") if exe else (None, b"", b"", 0, 0)
        report(run[0] == 70 and run[2] == FILL_DIAG,
               "refusal/arena", f"exit={run[0]} stderr={run[2]!r}")
        # Arena-cap boundary: one block sized to end within 8*k bytes of the
        # arena end, then alloc(0) + alloc(8). The bounded allocator reserves
        # the arena's last page for its state and grows on demand: a block that
        # does not fit the primary region moves the cursor to the overflow
        # region above the stack (mapped with MAP_FIXED_NOREPLACE), alloc(0)
        # returns 0 (C-runtime parity), and alloc(8) lands next to it, so every
        # k returns the stored 7 with no write into the guard gap. The
        # address-space ceiling itself is the bigalloc case above (exit 70).
        for k in range(5):
            want = (7, b"")
            rc, exe, err, wall, rss = build_run(f"fill_{k}", fill_source(k))
            run = capped([str(exe)], b"") if exe else (None, b"", b"", 0, 0)
            report((run[0], run[2]) == want, f"refusal/fill_{k}",
                   f"compile rc={rc}; exit={run[0]} stderr={run[2]!r} (want {want[0]})")
        deep = (b"fn f(n: i64) -> i64 {\n    if n == 0 {\n        return 0;\n    }\n"
                b"    return 1 + f(n - 1);\n}\nfn main() -> i64 {\n    return f(100000000);\n}\n")
        rc, exe, err, wall, rss = build_run("deeprec", deep)
        run = capped([str(exe)], b"") if exe else (None,) * 5
        report(run[0] == -11, "refusal/stack-guard", f"exit={run[0]} (SIGSEGV at the guard)")
        bad = (BOUNDED[0] + 1, BOUNDED[1], BOUNDED[2])
        rc, out, err, wall, rss = capped([str(BOUNDED_SEED)], user_image(b"fn main() -> i64 { return 1; }\n", bad))
        report(rc == 64 + 7 and out == b"" and err.startswith(b"error[native-layout]"),
               "refusal/layout", f"exit={rc} stdout={len(out)} B stderr={err[:40]!r}")
        rc, out, err, wall, rss = capped([str(DEFAULT_SEED)], user_image(b"fn main() -> i64 { return 1; }\n", None))
        report(rc < 0 and out == b"", "refusal/default-under-cap",
               f"default seed exit={rc} (cannot load under the cap: the original blocker)")

        # 7. bridge
        mindc = os.environ.get("MINDC_BIN")
        if mindc:
            src = td / "main.mind"
            src.write_bytes(CANDIDATES["keep"][0].encode() + b"\n" + CONSUMER_HARNESS.encode())
            art = td / "candidate.elf"
            env = {"PATH": "/nonexistent", "LANG": "C", "LC_ALL": "C",
                   "MINDC_STD_DIR": str(_REPO / "std")}
            def limit() -> None:
                resource.setrlimit(resource.RLIMIT_AS, (AS_CAP, AS_CAP))
            r = subprocess.run(core_limit_argv([str(pathlib.Path(mindc).resolve()), "build", str(src),
                                "--backend", "native", "--native-profile", "bounded",
                                "--emit", "binary", "--out", str(art)]),
                               cwd=_REPO, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, timeout=120, preexec_fn=limit)
            run = capped([str(art)], b"") if art.exists() else (None,) * 5
            report(r.returncode == 0 and run[0] == 0
                   and rw_loads(art.read_bytes()) == want_segments(),
                   "bridge", f"mindc rc={r.returncode} artifact run rc={run[0]} "
                   f"stderr={r.stderr.decode(errors='replace').strip()[-160:]!r}")
        else:
            print("  SKIP  bridge: MINDC_BIN not set")

    ok, detail = oom_verdict(oom0, oom_kills())
    report(ok, "oom", detail)
    print(f"  wall={time.monotonic() - t_start:.1f}s peak_child_rss="
          f"{resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss} KiB")
    if FAILS:
        print(f"FAIL ({len(FAILS)}): {', '.join(FAILS)}")
        return 1
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
