"""String-literal leg of the self-host differential fuzzer (STRLIT-RODATA twin).

The i64 leg of mindfuzz_self_host.py compares the native note path
(selftest_native_elf_u), which has no String literal, so a literal can never reach
the mic@3 nfn driver there. This leg generates programs that hold String literals
and hands each one to selftest_mic3_module_nfn (a forked child) and to
`mindc --emit-mic3`:

  equal bytes                      -> compared (byte-identical)
  twin 0 B                         -> refused (the fail-closed contract)
  twin bytes, oracle rejects       -> DIVERGENCE (the twin accepted a reject)
  twin bytes different from oracle -> DIVERGENCE (wrong bytes)
  child signal                     -> FAIL (a crash is never a refusal)

Own generator: random.Random(seed * 15485863 + 43). The first programs hold each
shape once, then a random draw (2 of 3 admitted, 1 of 3 refused shapes). The refused
shapes of the allow list (nb_strlit_cover.mind, nb_strlit_pre.mind) are an attribute before an item, an
`export { }` block, a `u8` param, a const before an alias, a literal `print` before a `while` with `break`,
a `&i64` struct field, `return` before a line break, an open `(`, two params of one name, `match` as a const value,
`true = 3;`, a struct with 17 fields, an integer above 2^64 - 1 and a chain of 200 operators.
"""

from __future__ import annotations

import ctypes
import os
import pathlib
import random
import re
import resource
import subprocess
import sys
import tempfile

LIT_COUNT = 120
STACK_BYTES = 1073741824
MEM_BYTES = 12884901888  # an oracle call that needs more fails (a 30000-deep if took 37 GB, a 100000-deep one over 150 GB)
PINNED_MIN_LIT_COMPARED = 40

# The verdicts of one comparison of the i64 leg.
MATCH = "match"
MISMATCH = "mismatch"
SKIP_SELFHOST = "skip-selfhost-closed"
SKIP_RUST = "skip-rust-rejected"

_P = ctypes.POINTER(ctypes.c_int64)
_WORDS = ["a", "", "ab", "hello", "x y", "k", "café", "fn", "let", "//", "probe", "g", "if", "0", "A_b"]
_PROBE = "pub fn probe() -> i64 { %s return %d; }\n"


def _lit(r: random.Random) -> str:
    return r.choice(_WORDS)


def _ret(r: random.Random) -> int:
    return r.randrange(0, 9)


# Admitted shapes: the oracle accepts and the twin must emit its bytes or refuse.
def _admitted(r: random.Random) -> list:
    a, b, n = _lit(r), _lit(r), _ret(r)
    return [
        _PROBE % ('let s: String = "%s";' % a, n),
        _PROBE % ('let s = "%s";' % a, n),
        _PROBE % ('let s: String = "%s"; let t: String = "%s";' % (a, a), n),
        "fn g(x: String) -> i64 { return %d; }\npub fn probe() -> i64 { return g(\"%s\"); }\n" % (n, a),
        "fn h() -> String { return \"%s\"; }\npub fn probe() -> i64 { let s: String = h(); return %d; }\n" % (a, n),
        "fn h() -> String { \"%s\" }\npub fn probe() -> i64 { let s: String = h(); return %d; }\n" % (a, n),
        _PROBE % ('print("%s");' % a, n),
        _PROBE % ('print("%s"); print("%s");' % (a, b), n),
        _PROBE % ('print("%s"); print(%d);' % (a, n), n),
        _PROBE % ('print("");', n),
        _PROBE % ('let probe: String = "probe";', n),
        "fn g(x: String) -> i64 { return %d; }\npub fn probe() -> i64 { let s: String = \"%s\"; return g(s); }\n" % (n, a),
        "fn f() -> i64 { return 1; }\nfn k() -> i64 { return 2; }\npub fn probe() -> i64 { let s: String = \"%s\"; return f() + k(); }\n" % a,
        "pub fn probe() -> i64 { let s: String = \"%s\"; let t: String = \"%s\"; return string_len(s) + string_len(t); }\n" % (a, b),
        "pub fn probe() -> i64 { let s: String = \"%s\"; return string_len(s); }\n" % a,
    ]


# Refused shapes: the twin must give 0 B whether or not the oracle accepts.
def _refused(r: random.Random) -> list:
    a, n = _lit(r), _ret(r)
    return [
        _PROBE % ('let s: String = "%s"; let t: String = "%s"; if s == t { return 1; }' % (a, a), n),
        _PROBE % ('let i: i64 = 0; while i < 2 { let s: String = "%s"; i = i + 1; }' % a, n),
        _PROBE % ('let i: i64 = %d; if i > 0 { let s: String = "%s"; }' % (n, a), n),
        _PROBE % ('print("a\\nb");', n),
        "pub fn probe(a: i64) -> i64 { assert(a > 0, \"%s\"); return %d; }\n" % (a, n),
        _PROBE % ('foo("%s");' % a, n),
        _PROBE % ('printI64("%s");' % a, n),
        _PROBE % ('panic("%s");' % a, n),
        _PROBE % ('print("%s", %d);' % (a, n), n),
        "struct P { x: i64 }\nimpl P { fn f(self) -> i64 { let s: String = \"%s\"; return 1; } }\npub fn probe() -> i64 { return %d; }\n" % (a, n),
        "type S = String;\nfn g(x: S) -> i64 { print(x); return 0; }\npub fn probe() -> i64 { return g(\"%s\"); }\n" % a,
        "#[inline]\nfn k() -> i64 { return 1; }\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (a, n),
        "export { probe }\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (a, n),
        "fn g(x: u8) -> i64 { return %d; }\npub fn probe() -> i64 { let s: String = \"%s\"; return g(1); }\n" % (n, a),
        "const C: i64 = %d;\ntype I = i64;\npub fn probe() -> i64 { let s: String = \"%s\"; return C; }\n" % (n, a),
        _PROBE % ('let x: i64 = %d; print("%s"); while x > 0 { break; }' % (n + 1, a), n),
        "struct P { x: &i64 }\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (a, n),
        "pub fn probe() -> i64 { let s: String = \"%s\"; return\r\n%d; }\n" % (a, n),
        "pub fn probe() -> i64 { let s: String = \"%s\"; return (%d; }\n" % (a, n),
        "fn g(x: i64, x: i64) -> i64 { return x; }\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (a, n),
        "const K: i64 = match;\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (a, n),
        _PROBE % ('let s: String = "%s"; true = 3;' % a, n),
        "struct P { %s }\npub fn probe() -> i64 { let s: String = \"%s\"; return %d; }\n" % (", ".join("f%d: i64" % i for i in range(17)), a, n),
        _PROBE % ('let s: String = "%s"; let k: i64 = 18446744073709551616;' % a, n),
        _PROBE % ('let s: String = "%s"; let k: i64 = %s1;' % (a, "1 + " * 200), n),
    ]


def programs(seed: int, count: int = LIT_COUNT) -> list:
    r = random.Random(seed * 15485863 + 43)
    first = _admitted(r) + _refused(r)
    out = list(first)
    while len(out) < count:
        pool = _admitted(r) if r.randrange(3) < 2 else _refused(r)
        out.append(r.choice(pool))
    return out[:count]


def expand_pin(text: str) -> bytes:
    """A pins.tsv source: \\n is a newline, \\r a CR, \\x09 a tab, %R<template>*N% is N copies ({i} = the copy index)."""
    rep = lambda m: "".join(m.group(1).replace("{i}", str(i)) for i in range(int(m.group(2))))  # noqa: E731
    return re.sub(r"%R<(.*?)>\*(\d+)%", rep, text.replace("\\n", "\n").replace("\\r", "\r").replace("\\x09", "\t"), flags=re.S).encode()


def _i64(addr: int, off: int = 0) -> int:
    return int(ctypes.cast(addr + off, _P)[0])


def _twin(so: str, src: bytes, mlir: bool = False, tail: bytes = b"") -> bytes:
    lib = ctypes.CDLL(so)
    sc = ctypes.create_string_buffer(src + tail, len(src) + len(tail) + 8)
    v = lambda x: ctypes.cast(x, ctypes.c_void_p).value  # noqa: E731
    if mlir:
        fn = lib.selftest_emit_mlir
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_int64] * 2
        es = fn(v(sc), len(src))
    else:
        fn = lib.selftest_mic3_module_nfn
        fn.restype = ctypes.c_void_p
        fn.argtypes = [ctypes.c_int64] * 5
        sb = ctypes.create_string_buffer(1 << 22)
        offs = (ctypes.c_int64 * 65536)()
        cc = (ctypes.c_int64 * 1)()
        es = fn(v(sc), len(src), v(sb), v(offs), v(cc))
    if not es:
        return b""
    h = _i64(es, 0)
    a, n = (_i64(h, 0), _i64(h, 8)) if h else (0, 0)
    return ctypes.string_at(a, n) if a and n > 0 else b""


def twin_child(so: str, src: bytes, mlir: bool = False, tail: bytes = b""):
    """(status, bytes): status 'ok' or 'signal'; each call in a forked child. `tail` sits in the buffer after the source (len unchanged)."""
    rd, wr = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rd)
        try:
            os.write(wr, b"K" + _twin(so, src, mlir, tail))
        except BaseException:  # noqa: BLE001 — a raise is not a refusal
            os.write(wr, b"E")
        os._exit(0)
    os.close(wr)
    chunks = []
    while True:
        c = os.read(rd, 1 << 20)
        if not c:
            break
        chunks.append(c)
    os.close(rd)
    _, st = os.waitpid(pid, 0)
    d = b"".join(chunks)
    if os.WIFSIGNALED(st) or not d.startswith(b"K"):
        return "signal", b""
    return "ok", d[1:]


def big_stack() -> None:
    """preexec_fn of each oracle call (R9 item 6): a 1 GiB stack limit, so a pin class never depends on the oracle build, and a 12 GiB memory limit. A failure raises: rc 1."""
    resource.setrlimit(resource.RLIMIT_STACK, (STACK_BYTES, STACK_BYTES))
    resource.setrlimit(resource.RLIMIT_AS, (MEM_BYTES, MEM_BYTES))


def oracle_end(r, out=None) -> bool:
    """The end of one oracle child (R10 item 8). True: OK, status 0 and the output is there (the file `out`, else stdout). False: REJECT, each other status above 0.
    BLOCKED is never a class: a signal, the time limit (r is the TimeoutExpired), status 0 with no output, or a stderr with `memory allocation` or
    `overflowed its stack` print a line that starts with `BLOCKED: oracle` and exit 1."""
    why = ""
    if isinstance(r, subprocess.TimeoutExpired):
        why = "time limit"
    elif r.returncode < 0:
        why = f"signal {-r.returncode}"
    elif r.returncode == 0 and not (out.exists() if out is not None else r.stdout):
        why = "status 0 with no output"
    elif any(w in (r.stderr or b"").decode(errors="replace") for w in ("memory allocation", "overflowed its stack")):
        why = "memory or stack exhausted"
    if why:
        print(f"BLOCKED: oracle {why}", flush=True)
        sys.exit(1)
    return r.returncode == 0


def oracle(mindc: str, src: bytes):
    with tempfile.TemporaryDirectory() as td:
        sp = pathlib.Path(td) / "m.mind"
        op = pathlib.Path(td) / "m.mic3"
        sp.write_bytes(src)
        try:
            r = subprocess.run([mindc, "--emit-mic3", str(op), str(sp)], capture_output=True, timeout=600, preexec_fn=big_stack)
        except subprocess.TimeoutExpired as e:
            oracle_end(e)
        return op.read_bytes() if oracle_end(r, op) else None


def run_literal_leg(so, mindc, seed: int) -> int:
    so, mindc = str(so), str(mindc)
    progs = programs(seed)
    compared = refused = 0
    for i, text in enumerate(progs):
        src = text.encode()
        status, got = twin_child(so, src)
        if status == "signal":
            print(f"FAIL  literal leg: program [{i}] killed the twin child (signal)\n{text}")
            return 1
        want = oracle(mindc, src)
        if not got:
            refused += 1
        elif want is not None and got == want:
            compared += 1
        else:
            why = "oracle rejects" if want is None else "bytes differ"
            print(f"FAIL  literal leg DIVERGENCE: program [{i}] twin={len(got)} B ({why})\n{text}")
            return 1
    if compared < PINNED_MIN_LIT_COMPARED:
        print(f"FAIL  literal leg: only {compared} of {len(progs)} programs compared "
              f"(floor {PINNED_MIN_LIT_COMPARED}, {refused} refused)  [seed={seed}]")
        return 1
    print(f"mindfuzz_self_host literal leg: 0 divergences - {len(progs)} generated, {compared} compared "
          f"byte-identical to mindc --emit-mic3, {refused} refused (fail-closed), "
          f"compared floor {PINNED_MIN_LIT_COMPARED}  [seed={seed}]")
    return 0


# The exit of the loop leaves while a `let` of its body hides the carried `x`.
HIDDEN_CARRIED = """fn main() -> i64 {
    let mut x: i64 = 5;
    let mut i: i64 = 0;
    while i < 4 {
        i = i + 1;
        x = x + 1;
        let x: i64 = 50;
        if i == 3 {
            break;
        }
    }
    return x;
}
"""


def check_fixed(harness, rt, label: str, name: str, src: str, wanted: tuple) -> bool:
    """Compare one fixed program both ways: its status must be in `wanted`, and
    whenever the self-host emits it, both runs must end with the same exit code."""
    st, shn, rn = harness.check_source(src)
    if st not in wanted:
        lines = [f"FAIL  [{label}] {name}: status={st}, want {' or '.join(wanted)} "
                 f"selfhost={shn.hex() if shn else '-'} rust={rn.hex() if rn else '-'}"]
        if st == MISMATCH:
            harness.diagnose(src, lines)
        print("\n".join(lines))
        return False
    if st == SKIP_SELFHOST:
        print(f"  PASS  [{label}] {name} refused (fail-closed)")
        return True
    why = rt.check(src, harness.seeded_elf(src))
    if why:
        print(f"FAIL  [{label}] {name}: {why}")
        return False
    verdict = "identical" if st == MATCH else "differs as listed"
    print(f"  PASS  [{label}] {name} note {shn.hex()[:12]}... {verdict}, runtime exit equal")
    return True
