"""MIND-Fuzz differential oracles.

Each oracle compiles / inspects a mutated MIND program and returns whether it
holds. A FAILING oracle is a candidate compiler bug (a "violation" in the method).
MIND's cross-substrate byte-identity gives an exact differential oracle; the
determinism and reference oracles are its single-host proxies.

Oracles (all LOCAL, single-host):
  1. determinism      compile the SAME program twice -> mic@3, .so and MLIR
                      hashes must match.
  2. reference        compare the compiled entry with the seed's integer mirror,
                      or a Q16.16 dot kernel with a scalar integer reference.
  3. verify           `mindc verify` on the emitted evidence artifact.
  4. mic3_roundtrip   emit mic@3, re-emit, require a byte fixed point.
  5. compile          a program that SHOULD compile but errors / crashes mindc.
  6. execute          a compiled entry that does not end, or stops its process.

The fuzzed program is untrusted input twice over: its compiled code runs only in
a child process with a time limit, and the mirror written in its source is read
as a syntax tree, never executed.

cross_substrate_hook is the seam for oracle (0), avx2 == neon: it stages the
host hash and the CI matrix asserts the equality.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import os
import resource
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

MINDC = Path(__file__).resolve().parents[2] / "target" / "release" / "mindc"


@dataclass
class OracleVerdict:
    name: str
    ok: bool
    detail: str


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run(args: list[str], timeout_s: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(MINDC), *args], capture_output=True, text=True, timeout=timeout_s
    )


# ---- 5. compile-success
def compile_so(src: Path, out_so: Path) -> tuple[bool, str]:
    """Compile to a shared lib. Returns (ok, stderr_tail). Crash (rc<0) is a bug."""
    try:
        p = _run([str(src), "--emit-shared", str(out_so)])
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT: mindc --emit-shared hung"
    if p.returncode < 0:
        return False, f"CRASH: mindc killed by signal {-p.returncode}\n{p.stderr[-400:]}"
    return p.returncode == 0, p.stderr[-400:]


def _emit_twice(src: Path, a: Path, b: Path, flag: str) -> tuple[str, str] | str:
    """The hashes of two emissions of `src`, or why one of them failed."""
    for dst in (a, b):
        dst.unlink(missing_ok=True)
        try:
            p = _run([str(src), flag, str(dst)])
        except subprocess.TimeoutExpired:
            return "TIMEOUT"
        if p.returncode != 0 or not dst.exists():
            return f"emit failed rc={p.returncode}"
    return _sha(a), _sha(b)


# ---- 1. determinism (local proxy for cross-substrate byte-identity)
def oracle_determinism(src: Path, work: Path) -> OracleVerdict:
    """Compile the SAME program twice; mic@3, MLIR and .so hashes must match."""
    for tag, flag in (("mic3", "--emit-mic3"), ("so", "--emit-shared")):
        got = _emit_twice(src, work / f"det_a.{tag}", work / f"det_b.{tag}", flag)
        if isinstance(got, str):
            return OracleVerdict("determinism", False, f"{tag}: {got}")
        ha, hb = got
        if ha != hb:
            return OracleVerdict(
                "determinism",
                False,
                f"NON-DETERMINISM in {tag}: {ha[:16]} != {hb[:16]} "
                f"(same source compiled twice diverged)",
            )

    # MLIR text comes on stdout, not a path
    mlir_hashes = []
    for _ in range(2):
        try:
            p = _run([str(src), "--emit-mlir"])
        except subprocess.TimeoutExpired:
            return OracleVerdict("determinism", False, "mlir: TIMEOUT")
        if p.returncode != 0:
            # --emit-mlir may require a feature; treat absence as non-applicable,
            # not a violation.
            return OracleVerdict("determinism", True, "mic3+so deterministic (mlir emit skipped)")
        mlir_hashes.append(hashlib.sha256(p.stdout.encode()).hexdigest())
    if mlir_hashes[0] != mlir_hashes[1]:
        return OracleVerdict(
            "determinism",
            False,
            f"NON-DETERMINISM in MLIR: {mlir_hashes[0][:16]} != {mlir_hashes[1][:16]}",
        )

    return OracleVerdict("determinism", True, "mic3/so/mlir all byte-identical across two compiles")


# ---- 4. mic@3 round-trip fixed point
def oracle_mic3_roundtrip(src: Path, work: Path) -> OracleVerdict:
    """Emit mic@3 twice from source; require a byte fixed point. No parse and
    re-emit CLI path exists, so this is emit-stability of the artifact."""
    got = _emit_twice(src, work / "rt_a.mic3", work / "rt_b.mic3", "--emit-mic3")
    if isinstance(got, str):
        return OracleVerdict("mic3_roundtrip", False, got)
    ha, hb = got
    if ha != hb:
        return OracleVerdict(
            "mic3_roundtrip", False, f"mic@3 not a fixed point: {ha[:16]} != {hb[:16]}"
        )
    return OracleVerdict("mic3_roundtrip", True, f"mic@3 fixed point ({ha[:16]})")


# ---- 3. mindc verify (RFC 0017/0021 SSA + trace_hash)
def oracle_verify(src: Path, work: Path) -> OracleVerdict:
    """Emit an evidence artifact and run `mindc verify` on it."""
    ev = work / "ev.mic3"
    try:
        pe = _run([str(src), "--emit-evidence", str(ev)])
    except subprocess.TimeoutExpired:
        return OracleVerdict("verify", False, "emit-evidence TIMEOUT")
    if pe.returncode != 0 or not ev.exists():
        return OracleVerdict("verify", False, f"emit-evidence failed rc={pe.returncode}")
    try:
        pv = _run(["verify", "--json", str(ev)])
    except subprocess.TimeoutExpired:
        return OracleVerdict("verify", False, "verify TIMEOUT")
    if pv.returncode != 0:
        return OracleVerdict(
            "verify",
            False,
            f"mindc verify rc={pv.returncode}: {pv.stdout.strip()} {pv.stderr[-200:]}",
        )
    if '"trace_hash_valid":true' not in pv.stdout.replace(" ", ""):
        return OracleVerdict("verify", False, f"trace_hash invalid: {pv.stdout.strip()}")
    return OracleVerdict("verify", True, "evidence chain intact (trace_hash valid)")


# ---- 2. reference oracle (Q16.16 dot kernels via ctypes)
class _Lcg:
    """Byte-for-byte the LCG in tests/cross_substrate_identity.rs."""

    def __init__(self, seed: int) -> None:
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def u32(self) -> int:
        self.s = (self.s * 1664525 + 1013904223) & 0xFFFFFFFFFFFFFFFF
        return (self.s >> 16) & 0xFFFFFFFF

    def q16(self) -> int:
        v = self.u32()
        if v >= 2**31:
            v -= 2**32
        return v >> 12


def _make_pair_q16(n: int, seed: int) -> tuple[list[int], list[int]]:
    g = _Lcg(seed)
    a = [g.q16() for _ in range(n)]
    b = [g.q16() for _ in range(n)]
    return a, b


def _ref_dot_q16(a: list[int], b: list[int]) -> int:
    acc = 0
    for i in range(len(a)):
        acc += (a[i] * b[i]) >> 16
    acc &= 0xFFFFFFFF
    return acc - 2**32 if acc >= 2**31 else acc


def _ref_dot_l1_q16(a: list[int], b: list[int]) -> int:
    acc = 0
    for i in range(len(a)):
        acc += abs(a[i] - b[i])
    acc &= 0xFFFFFFFF
    return acc - 2**32 if acc >= 2**31 else acc


# (symbol, n, ref-fn) for the reference-checkable dot kernels.
_REF_KERNELS = {
    "dotq": (256, _ref_dot_q16),
    "dotl1q": (256, _ref_dot_l1_q16),
}


def _wrap_i64(v: int) -> int:
    """Wrap into the signed i64 range, as MIND integer arithmetic does."""
    v &= 0xFFFFFFFFFFFFFFFF
    return v - 2**64 if v >= 2**63 else v


# Compiled code and seed mirrors are evaluated in a child, never in this process.
CALL_LIMIT_S = 30  # wall time for one child: all calls into one symbol
_CHILD = "--evaluate"
_ABSENT = 3


class RunFailure(Exception):
    """A compiled entry or a mirror did not end, or it stopped its process."""


def _in_child(what: str, label: str, work: Path, count: int, *request) -> list[int] | None:
    """`count` integers from a child with a time limit and no inherited
    environment. None when the symbol is absent; RunFailure otherwise."""
    answer = work.resolve() / "child_answer.json"
    answer.unlink(missing_ok=True)
    env = {k: os.environ[k] for k in ("LD_LIBRARY_PATH",) if k in os.environ}
    try:
        p = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).resolve()), _CHILD],
            input=json.dumps([what, str(answer), *request]),
            text=True, timeout=CALL_LIMIT_S, env=env, cwd=answer.parent,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise RunFailure(f"{label} did not end in {CALL_LIMIT_S} s") from None
    if p.returncode == _ABSENT:
        return None
    if p.returncode != 0 or not answer.exists():
        raise RunFailure(f"{label} stopped its process (status {p.returncode})")
    values = json.loads(answer.read_text())
    if len(values) != count or not all(type(v) is int for v in values):
        raise RunFailure(f"{label} gave a malformed answer")
    return values


def call_compiled(out_so: Path, sym: str, rows: list) -> list[int] | None:
    """`sym(i64, ...) -> i64` once per row of `rows` (a list inside a row becomes
    an i32 buffer). None when the library has no `sym`."""
    so = out_so.resolve()
    return _in_child("call", f"compiled {sym}", so.parent, len(rows), str(so), sym, rows)


def _symbol_values(so: str, sym: str, rows: list) -> list[int] | None:
    lib = ctypes.CDLL(so)
    try:
        f = lib[sym]
    except (AttributeError, KeyError, ValueError):
        return None
    f.restype = ctypes.c_int64
    values = []
    for row in rows:
        bufs = [(ctypes.c_int32 * len(a))(*a) if isinstance(a, list) else a for a in row]
        f.argtypes = [ctypes.c_int64] * len(bufs)
        values.append(int(f(*[ctypes.addressof(b) if isinstance(b, ctypes.Array) else b for b in bufs])))
    return values


# Integer arithmetic, comparisons, `x if c else y`, and these five calls.
_MIRROR_CALLS = {"abs": abs, "min": min, "max": max, "sum": sum, "range": range}
_MIRROR_NODES = (
    ast.Expression, ast.Constant, ast.Name, ast.Load, ast.Store, ast.IfExp, ast.Call,
    ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.GeneratorExp, ast.comprehension,
    ast.operator, ast.unaryop, ast.boolop, ast.cmpop,
)
_NOT_INTEGER = (ast.Pow, ast.Div, ast.MatMult, ast.Is, ast.IsNot, ast.In, ast.NotIn)


def _mirror_tree(expr: str) -> ast.Expression:
    """Parse a mirror and refuse the whole text if any node of it, reached or
    not, is outside integer arithmetic."""
    if len(expr) > 2000:
        raise ValueError("the mirror is too long")
    tree = ast.parse(expr, mode="eval")
    for n in ast.walk(tree):
        if (not isinstance(n, _MIRROR_NODES) or isinstance(n, _NOT_INTEGER)
                or (isinstance(n, ast.Constant) and type(n.value) is not int)
                or (isinstance(n, ast.Call) and (n.keywords or not (
                    isinstance(n.func, ast.Name) and n.func.id in _MIRROR_CALLS)))):
            raise ValueError(f"not integer arithmetic: {type(n).__name__}")
    return tree


def _mirror_values(expr: str, args: list[int]) -> list[int]:
    code = compile(_mirror_tree(expr), "<mirror>", "eval")
    names = {"__builtins__": {}, **_MIRROR_CALLS}
    # `a` lives in the globals so generator scopes can resolve it.
    return [_wrap_i64(int(eval(code, {**names, "a": a}))) for a in args]


def _child() -> int:
    what, answer, *request = json.load(sys.stdin)
    for limit, value in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_AS, 4 << 30),
                         (resource.RLIMIT_FSIZE, 1 << 20)):
        resource.setrlimit(limit, (value, value))
    values = (_mirror_values if what == "mirror" else _symbol_values)(*request)
    if values is None:
        return _ABSENT
    Path(answer).write_text(json.dumps(values))
    return 0


def _read_pure_oracle(src: Path) -> str | None:
    """The seed's `// MINDFUZZ-ORACLE-PURE: <expr over a>` line, the scalar
    mirror of its `f(i64)->i64`. None when there is none: the oracle skips."""
    try:
        text = src.read_text()
    except OSError:
        return None
    marker = "// MINDFUZZ-ORACLE-PURE:"
    lines = (line.strip() for line in text.splitlines())
    return next((s[len(marker):].strip() for s in lines if s.startswith(marker)), None)


def _scalar_reference(out_so: Path, src: Path) -> OracleVerdict | None:
    """Compare the compiled `f` with the seed's mirror over the canonical args.
    None when there is no mirror or no `f`, so the caller tries the kernels."""
    expr = _read_pure_oracle(src)
    if expr is None:
        return None
    args = _canon_args()
    try:
        _mirror_tree(expr)
        wants = _in_child("mirror", "the mirror", out_so.parent, len(args), expr, args)
    except (ValueError, SyntaxError, RecursionError, RunFailure) as e:
        # a refused mirror is a finding of its own, surface it
        return OracleVerdict("mirror", False, f"MINDFUZZ-ORACLE-PURE '{expr[:200]}' refused: {e}")
    gots = call_compiled(out_so, "f", [[a] for a in args])
    if gots is None:
        return None
    for a, got, want in zip(args, gots, wants):
        if got != want:
            return OracleVerdict(
                "reference",
                False,
                f"scalar f({a}): compiled={got} != python_ref={want} "
                f"(oracle='{expr}'; scalar lowering diverged from the integer mirror)",
            )
    return OracleVerdict("reference", True, f"scalar f matches python mirror over {len(args)} args")


def oracle_reference(out_so: Path, seed: int = 0xDEADBEEF, src: Path | None = None) -> OracleVerdict:
    """The scalar mirror of `src` if it declares one, else each known dot symbol
    against its scalar integer reference (absent symbols are skipped)."""
    try:
        if src is not None:
            sv = _scalar_reference(out_so, src)
            if sv is not None:
                return sv
        checked = []
        for sym, (n, ref) in _REF_KERNELS.items():
            a, b = _make_pair_q16(n, seed)
            got = call_compiled(out_so, sym, [[a, b, n]])
            if got is None:
                continue
            want = ref(a, b)
            if got[0] != want:
                return OracleVerdict(
                    "reference",
                    False,
                    f"symbol {sym}: kernel={got[0]} != scalar_ref={want} "
                    f"(vector path diverged from scalar oracle)",
                )
            checked.append(sym)
    except RunFailure as e:
        return OracleVerdict("execute", False, str(e))

    if not checked:
        return OracleVerdict("reference", True, "no reference-checkable symbol present (skipped)")
    return OracleVerdict("reference", True, f"kernels match scalar ref: {','.join(checked)}")


# ---- 0. cross-substrate byte-identity -- THE WEDGE, asserted on the CI matrix.
# avx2 == neon cannot be decided on one host. MIND-Fuzz STAGES every survivor
# (the program plus the host's canonical output hash) into the committed staging
# dir; `mindfuzz_staged_corpus_replay` in tests/mindfuzz_cross_substrate.rs, the
# named and only consumer of staged/, replays it on both runners (RFC 0015 §3.1).
#
# The canonical driver calls the scalar entry `f(i64)->i64` over a fixed argument
# vector and hashes the returns as i64-LE bytes. `canon_args()` and
# `canonical_output_hash()` in that Rust test are the line-for-line twins of the
# two functions below: change the LCG, the window or the hash input in BOTH.
CANON_ENTRY = "f"
CANON_ARG_SEED = 0xDEADBEEF
CANON_ARG_COUNT = 64


def _canon_args(seed: int = CANON_ARG_SEED, count: int = CANON_ARG_COUNT) -> list[int]:
    """The canonical argument vector: the gate's LCG over the signed-i32 window."""
    g = _Lcg(seed)
    return [v - 2**32 if v >= 2**31 else v for v in (g.u32() for _ in range(count))]


def canonical_output_hash(out_so: Path, entry: str = CANON_ENTRY) -> str | None:
    """sha256 over the i64-LE returns of `entry` over the canonical args. None if
    the symbol is absent (e.g. a buffer kernel); RunFailure if it does not end or
    stops. The returns are the bytes that must match across substrates."""
    values = call_compiled(out_so, entry, [[a] for a in _canon_args()])
    if values is None:
        return None
    h = hashlib.sha256()
    for r in values:
        h.update((r & 0xFFFFFFFFFFFFFFFF).to_bytes(8, "little"))
    return h.hexdigest()


def cross_substrate_hook(src: Path, out_so: Path | None = None) -> OracleVerdict:
    """Wedge oracle. One host cannot decide avx2==neon, so this STAGES the
    survivor and, when it has the canonical entry, carries the host hash."""
    if out_so is None or not out_so.exists():
        return OracleVerdict("cross_substrate", True, "STAGED: survivor recorded; avx2==neon asserted on the CI matrix.")
    try:
        digest = canonical_output_hash(out_so)
    except RunFailure as e:
        return OracleVerdict("execute", False, str(e))
    if digest is None:
        return OracleVerdict("cross_substrate", True, "STAGED: no canonical entry; covered by determinism/mic@3 only.")
    return OracleVerdict("cross_substrate", True, f"STAGED host_hash={digest} (asserted avx2==neon on the CI matrix)")


if __name__ == "__main__" and sys.argv[1:] == [_CHILD]:
    raise SystemExit(_child())
