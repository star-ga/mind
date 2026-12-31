"""
Whole-module mic@3 self-host FLIP gate.

Compares the current self-host MIND compiler's canonical binary IR with the
reference compiler on the exact current compiler source: main.mind + the
COMPILER_COMPONENTS parts as ONE translation unit (`single_unit`: the intra-unit
`import <part>;` lines dropped, as the parts are inline). The byte comparison
binds this source and these built instruments; it is not a general compiler
correctness proof, a runtime/type-soundness result, or pin qualification.

Feed that unit to selftest_mic3_module_nfn in the freshly built library and
compare the emitted mic@3 bytes against mindc --emit-mic3 on the same input.
Both legs get the same bytes. The Rust leg cannot take the unit with its part
imports: standalone it refuses a local import (E2003), and as a Mind.toml project
it adds the project struct registry (qualified std/crate structs) to the module.
Additive record-binding regressions retain this original whole-module comparison
and exercise descriptor-slot versus resolved-SSA-ID references; String-literal rows
prove const.str (wire 0x05) byte equality in each admitted position.
Refusal pins hold else forms and String-literal positions (nb_strlit.mind) that the
reference accepts and this emitter refuses; a pin is red when the emitter admits its form.

Verdicts:
  PASS  — nfn(main.mind) == mindc --emit-mic3 main.mind, byte-identical
  FAIL  — first differing byte + the surrounding window from each side
  BLOCKED — .so / mindc missing, or the driver returned no bytes

CI: point MINDC_SO at the freshly built self-host .so; a missing .so then HARD-FAILS
(refuses to skip, no false green). Local runs default to the .so next to this script.
"""

import ctypes
import os
import pathlib
import subprocess
import sys
import tempfile

_HERE = pathlib.Path(__file__).parent.resolve()
_DEFAULT_SO = _HERE / "libmindc_mind.so"  # legacy in-tree path (fallback only)
# MINDC_SO (CI) verbatim; else build the self-host .so FRESH — never trust a
# stale in-tree libmindc_mind.so (a cargo build does not regenerate it).
sys.path.insert(0, str(_HERE))
from _selfhost_so import resolve_mindc, resolve_so  # noqa: E402
from _selfhost_sources import compiler_library, single_unit  # noqa: E402
from _mindfuzz_strlit import big_stack, expand_pin, oracle_end, twin_child  # noqa: E402

SO = resolve_so()
MINDC = pathlib.Path(resolve_mindc())
MAIN = _HERE / "main.mind"

_P = ctypes.POINTER(ctypes.c_int64)


def _i64(addr, off=0):
    return int(ctypes.cast(addr + off, _P)[0])


def _read_string_record(handle):
    """EmitState.buf -> String record {addr, len, cap}; return its bytes."""
    if not handle:
        return b""
    addr, length = _i64(handle, 0), _i64(handle, 8)
    if not addr or not length:
        return b""
    p = ctypes.cast(addr, ctypes.POINTER(ctypes.c_int8))
    return bytes(int(p[i]) & 0xFF for i in range(length))


def oracle_mic3(src: str, real=None, err=None):
    """mindc --emit-mic3 of src (a temp file), or of the file `real` itself (a corpus program keeps its path); err (a list) gets its stderr."""
    with tempfile.TemporaryDirectory() as td:
        sp = real or pathlib.Path(td) / "m.mind"
        op = pathlib.Path(td) / "m.mic3"
        if real is None:
            sp.write_text(src)
        result = subprocess.run(
            [str(MINDC), "--emit-mic3", str(op), str(sp)],
            capture_output=True,
            preexec_fn=big_stack,
        )
        if err is not None:
            err.append(result.stderr.decode(errors="replace"))
        return op.read_bytes() if oracle_end(result, op) else None


def nfn_mic3(src: str):
    lib = ctypes.CDLL(str(SO))
    fn = lib.selftest_mic3_module_nfn
    fn.restype = ctypes.c_void_p
    fn.argtypes = [ctypes.c_int64] * 5
    sb = src.encode()
    sc = ctypes.create_string_buffer(sb, len(sb) + 4096)
    strbuf = ctypes.create_string_buffer((1 << 18) + len(sb) * 9 // 4)  # as the native driver sizes them
    offs = (ctypes.c_int64 * (8192 + len(sb) // 2 + len(sb) // 8))()
    cc = (ctypes.c_int64 * 1)()
    es = fn(
        ctypes.cast(sc, ctypes.c_void_p).value,
        len(sb),
        ctypes.cast(strbuf, ctypes.c_void_p).value,
        ctypes.cast(offs, ctypes.c_void_p).value,
        ctypes.cast(cc, ctypes.c_void_p).value,
    )
    return _read_string_record(_i64(es, 0)) if es else b""


# Additive regression cases for the descriptor-slot versus resolved-SSA-ID boundary.
# Local let-call bindings exposed wrong MIC references even when module lengths
# matched. Preserve exact source bytes; these checks do not assert runtime typing.
RECORD_BINDING_CASES = [
    ('parameter-control',
     'struct Other { v:i64 }\npub fn probe(a:i64,b:i64)->Ghost{Ghost{x:a,y:b}}\n'),
    ('let-call-record',
     'struct Other { v:i64 }\npub fn probe(p:i64)->Ghost{let a:i64=__mind_load_i64(p);let b:i64=__mind_load_i64(p+8);let c:i64=__mind_load_i64(p+16);Ghost{x:a,y:b,z:c}}\n'),
    ('let-call-no-schema',
     'pub fn probe(p:i64)->Ghost{let a:i64=__mind_load_i64(p);let b:i64=__mind_load_i64(p+8);Ghost{x:a,y:b}}\n'),
    ('let-arithmetic-record',
     'struct Other { v:i64 }\npub fn probe(p:i64)->Ghost{let a:i64=p+2;let b:i64=a*3;Ghost{x:a,y:b}}\n'),
    ('let-call-known',
     'struct Ghost{x:i64,y:i64}\npub fn probe(p:i64)->Ghost{let a:i64=__mind_load_i64(p);let b:i64=__mind_load_i64(p+8);Ghost{x:a,y:b}}\n'),
    ('local-shadow-record',
     'struct Other { v:i64 }\npub fn probe(a:i64)->Ghost{let a:i64=a+2;let b:i64=a*3;Ghost{x:a,y:b}}\n'),
    ('nested-let-record',
     'struct Other { v:i64 }\npub fn probe(p:i64)->Ghost{let a:i64=p+2;Ghost{x:Inner{v:a},y:a}}\n'),
    ('array-let-record',
     'struct Other { v:i64 }\npub fn probe(p:i64)->i64{let a:i64=p+2;let xs=[Ghost{x:a}];0}\n'),
    # An inner if assigns a let-mut of a block that returns: the later read is the merge id.
    ('returning-block-merge-read',
     'pub fn probe(w:i64,a:i64)->i64{if w!=0{let mut site:i64=a;if w==5{site=7;}return site+1;}a}\n'),
    # A returning block rebinds an outer name: the merge after it keeps the pre-block id.
    ('outer-name-after-returning-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}return s+1;}s}\n'),
    ('outer-name-after-returning-assign',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=7;return s+1;}s}\n'),
    ('outer-name-after-returning-while',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{while s<9{s=s+1;}return s+1;}s}\n'),
    ('outer-names-after-returning-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{if w==5{s=7;t=8;}return s+t;}s+t}\n'),
    # A returning block writes an outer name twice (a prefix assign, a while or a segment, then a later
    # segment): the reference merges by name, so the block emits ONE binding + merge for it.
    ('returning-assign-then-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}return s;}s}\n'),
    ('returning-assign-then-if-noread',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}return s;}0}\n'),
    ('returning-assign-then-if-ret0',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}return 0;}s}\n'),
    ('returning-mul-assign-then-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s*2;if w==5{s=7;}return s;}s*3}\n'),
    ('returning-two-ifs',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}if w==6{s=8;}return s;}s}\n'),
    ('returning-assign-two-ifs',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}if w==6{s=8;}return s;}s}\n'),
    ('returning-if-assign-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}s=s+1;if w==6{s=8;}return s;}s}\n'),
    ('returning-two-names-then-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{s=s+1;t=t+2;if w==5{s=7;t=9;}return s+t;}s+t}\n'),
    ('returning-two-names-order',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{t=t+2;s=s+1;if w==5{s=7;}return s+t;}s+t}\n'),
    ('returning-two-names-cross',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{s=s+1;if w==5{t=9;}if w==6{s=7;}return s+t;}s+t}\n'),
    ('returning-while-then-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{while s<9{s=s+1;}if w==5{s=7;}return s;}s}\n'),
    ('returning-assign-if-while',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}while s<9{s=s+1;}return s;}s}\n'),
    ('returning-assign-while',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;while s<9{s=s+1;}return s;}s}\n'),
    ('returning-if-then-while',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}while s<9{s=s+1;}return s;}s}\n'),
    ('returning-nested-returning-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;return s;}return s;}s}\n'),
    ('returning-inner-returning-block',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=s+1;if w==6{s=7;}return s;}return s+1;}s}\n'),
    ('returning-local-let-then-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{let mut q:i64=1;q=q+1;if w==5{q=7;}return q;}s}\n'),
    # An outer write made BEFORE a later shadowing `let` of the same name in a returning block still
    # escapes (one binding + merge); writes after the shadow are local. The last three are controls.
    ('returning-assign-then-shadow',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let s:i64=99;return s;}s}\n'),
    ('returning-assign-seg-then-shadow',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}let s:i64=99;return s;}s}\n'),
    ('returning-seg-then-shadow',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}let s:i64=99;return s;}s}\n'),
    ('returning-while-then-shadow',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{while s<9{s=s+1;}let s:i64=99;return s;}s}\n'),
    ('returning-assign-shadow-assign',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let mut s:i64=3;s=s+2;return s;}s}\n'),
    ('returning-assign-shadow-seg',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let mut s:i64=3;if w==5{s=7;}return s;}s}\n'),
    ('returning-assign-shadow-reads-outer',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let s:i64=s+5;return s;}s}\n'),
    ('returning-two-names-shadow-s',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{s=s+1;t=t+2;let s:i64=99;return s+t;}s+t}\n'),
    ('returning-two-names-shadow-t-seg',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{s=s+1;t=t+2;let t:i64=99;if w==5{s=7;}return s+t;}s+t}\n'),
    ('returning-assign-shadow-while',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let mut s:i64=3;while s<9{s=s+1;}return s;}s}\n'),
    ('returning-assign-shadow-twice',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let s:i64=99;let s:i64=s+1;return s;}s}\n'),
    ('returning-assign-shadow-ret0',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;let s:i64=99;return 0;}s}\n'),
    ('returning-shadow-only',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{let s:i64=99;return s;}s}\n'),
    ('returning-shadow-then-assign',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{let mut s:i64=99;s=s+1;return s;}s}\n'),
    ('returning-shadow-then-seg',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{let mut s:i64=99;if w==5{s=7;}return s;}s}\n'),
    # String literals the twin admits (nb_strlit.mind): one const.str each, wire 0x05.
    ('literal-call-arg', 'fn g(x: String) -> i64 { return 1; }\npub fn probe() -> i64 { return g("ab"); }\n'),
    ('literal-return', 'fn h() -> String { return "x"; }\npub fn probe() -> i64 { let s: String = h(); return 0; }\n'),
    ('literal-dup-print-empty', 'pub fn probe() -> i64 { let a: String = "k"; let b: String = "k"; print(""); return 1; }\n'),
    ('literal-name-arg', 'fn g(x: String) -> i64 { return 2; }\npub fn probe() -> i64 { let s: String = "q"; return g(s); }\n'),
    # 1,025 literal-bound names in one fn: the table grows.
    ('literal-names-1025', 'pub fn probe() -> i64 { ' + ''.join('let s%d: String = "a"; ' % i for i in range(1025)) + 'return 0; }\n'),
    ('falling-assign-if-then-else',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}}else{s=s+2;}s}\n'),
]
RECORD_BINDING_CASES.extend((f'signature-form-{n}', f'{d}\npub fn f(x: {t}) -> i64 {{ 1 }}\n') for n, (d, t) in enumerate([('', '[i64]'), ('', 'Vec<i64,>'), ('', 'Tensor<f32, [2, 3]>'), ('type F = f32;', 'tensor<F[2]>'), ('type N = i64;', 'tensor<f32[N]>'), ('type Vec = u64;', 'Vec<i64>'), ('', 'Vec<i64>'), ('', 'Vec'), ('', 'Option<Vec<Vec<u8>>>'), ('', 'Vec<map<i64, Vec<(i64, i64)>>>'), ('pub struct Vec { x: i64 }', 'array<Vec>'), ('pub struct Vec { x: i64 }', 'Vec<i64>'), ('pub enum Vec { A, B }', 'Vec<i64>'), ('', '[u8; 007]'), (''.join(['type C0 = u64;\n'] + [f'type C{i} = C{i - 1};\n' for i in range(1, 4096)]), 'C4095')]))  # a form that the host writes anew, a list by each of its two names, and a chain of 4,096 names
RECORD_BINDING_CASES.append(('signature-aliases', 'type R = [f64; 4];\ntype I = u64;\ntype S = R;\ntype U = S;\ntype P = (i64, I);\ntype O = (I,);\ntype G = Vec<Vec<I>>;\ntype E = Result<I, i64>;\ntype H = &I;\ntype A = [I; 2];\npub fn a(x: R) -> U { x }\npub fn b(x: P, y: O) -> i64 { 1 }\npub fn c(x: G, y: E) -> i64 { 1 }\npub fn d(x: [R; 2], y: Option<R>) -> i64 { 1 }\npub fn e(x: &[S], y: H) -> i64 { 1 }\npub fn f(x: A, y: usize, z: Late) -> i64 { 1 }\ntype Late = [usize; 3];\ntype C0 = [I; 2];\n' + ''.join(f'type C{n} = C{n - 1};\n' for n in range(1, 66)) + 'pub fn g(x: C65, y: Option<C65>) -> i64 { 1 }\n'))  # each alias form, and a chain of 65 names
# Else forms in or around a returning block: the reference accepts each one and the self-host emitter
# REFUSES it (no bytes, fail closed). Each pin is red when the emitter admits the form: an admitted
# form must then prove byte equality as a row of RECORD_BINDING_CASES.
RECORD_BINDING_REFUSED_CASES = [
    # A constant with an operator in its value: the reference records the operation.
    ('computed-const', 'const B: i64 = 7;\nconst A: i64 = 2 + 3 * 4;\nfn main() -> i64 { return A; }\n'),
    ('returning-inner-if-else',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}else{s=8;}return s;}s}\n'),
    ('returning-if-else-assign-if',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}else{s=8;}s=s+1;if w==6{s=9;}return s;}s}\n'),
    ('returning-then-else-falls',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{s=s+1;if w==5{s=7;}return s;}else{s=s+2;}s}\n'),
    ('falling-then-returning-else',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w==0{s=s+2;}else{s=s+1;if w==5{s=7;}return s;}s}\n'),
    ('returning-inner-if-else-twice',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;if w!=0{if w==5{s=7;}else{s=8;}if w==6{s=1;}else{s=2;}return s;}s}\n'),
    ('returning-two-names-inner-else',
     'pub fn probe(w:i64,a:i64)->i64{let mut s:i64=a;let mut t:i64=w;if w!=0{s=s+1;t=t+1;if w==5{t=7;}else{s=8;}return s+t;}s+t}\n'),
    # String literals the twin refuses (nb_strlit.mind): Rust decodes an escape, rewrites `==` of two
    # Strings to __mind_string_eq and prints a String's bytes; a struct field literal is never marked.
    ('literal-escape', 'pub fn probe() -> i64 { print("a\\nb"); return 0; }\n'),
    ('literal-name-eq', 'pub fn probe() -> i64 { let a: String = "k"; let b: String = "k"; if a == b { return 1; } return 0; }\n'),
    ('literal-name-print', 'pub fn probe() -> i64 { let s: String = "ab"; print(s); return 0; }\n'),
    ('literal-struct-field', 'struct P { s: String }\npub fn probe() -> i64 { let p: P = P { s: "x" }; return 0; }\n'),
    # A String the twin cannot type next to a literal: a String param in ==, a call result in ==
    # and in print, a String-annotated let and an untyped let of a call in print, an unknown kind.
    ('literal-string-param-eq', 'fn g(x: String, y: String) -> i64 { if x == y { return 1; } return 0; }\npub fn probe() -> i64 { return g("a", "a"); }\n'),
    ('literal-call-eq', 'fn h() -> String { return "x"; }\npub fn probe() -> i64 { if h() == h() { return 1; } return 0; }\n'),
    ('literal-print-call', 'fn h() -> String { return "x"; }\npub fn probe() -> i64 { print(h()); return 0; }\n'),
    ('literal-let-string-print', 'fn h(t: i64) -> String { return "x"; }\npub fn probe() -> i64 { let s: String = h(1); print(s); return 0; }\n'),
    ('literal-let-untyped-print', 'fn h() -> String { return "x"; }\npub fn probe() -> i64 { let s = h(); print(s); return 0; }\n'),
    ('type-in-brackets', 'fn h() -> (i64) { 1 }\npub fn probe() -> i64 { h() }\n'), ('own-usize', 'struct usize { a: i64 }\npub fn f(x: usize) -> i64 { 1 }\n'), ('own-usize-param', 'fn g<usize>(y: usize) -> i64 { 1 }\npub fn f(x: usize) -> i64 { 1 }\n'),
    ('literal-struct-lit', 'struct P { x: i64 }\npub fn probe() -> i64 { let p: P = P { x: 1 }; print("s"); return p.x; }\n'),
]


def record_binding_regressions():
    failures = 0
    for label, source in RECORD_BINDING_CASES:
        oracle = oracle_mic3(source)
        try:
            emitted = nfn_mic3(source)
        except Exception as exc:  # noqa: BLE001 — refusal/crash is not success
            print(f"FAIL: record binding {label}: driver raised {exc!r}")
            failures += 1
            continue
        if not oracle or not emitted or emitted != oracle:
            print(
                f"FAIL: record binding {label}: "
                f"nfn={len(emitted)} B oracle={len(oracle or b'')} B"
            )
            failures += 1
    if failures:
        print(f"FAIL: record binding regressions {len(RECORD_BINDING_CASES) - failures}/{len(RECORD_BINDING_CASES)}")
        return 1
    print(f"PASS: record binding regressions {len(RECORD_BINDING_CASES)}/{len(RECORD_BINDING_CASES)} byte-identical")
    return 0


def record_binding_refusal_pins():
    failures = 0
    for label, source in RECORD_BINDING_REFUSED_CASES:
        oracle = oracle_mic3(source)
        try:
            emitted = nfn_mic3(source)
        except Exception as exc:  # noqa: BLE001 — a crash is not a refusal
            print(f"FAIL: refusal pin {label}: driver raised {exc!r}")
            failures += 1
            continue
        if not oracle or emitted:
            verdict = "equal: move it to RECORD_BINDING_CASES" if emitted and emitted == oracle else "bytes differ"
            print(f"FAIL: refusal pin {label}: nfn={len(emitted)} B oracle={len(oracle or b'')} B ({verdict})")
            failures += 1
    if failures:
        print(f"FAIL: refusal pins {len(RECORD_BINDING_REFUSED_CASES) - failures}/{len(RECORD_BINDING_REFUSED_CASES)}")
        return 1
    print(f"PASS: refusal pins {len(RECORD_BINDING_REFUSED_CASES)}/{len(RECORD_BINDING_REFUSED_CASES)} refused, reference accepts")
    return 0


def _tsv(name, cols):
    """Rows of testdata/<name>, `cols` tab-separated fields (the last one may hold a tab)."""
    return [ln.split("\t", cols - 1) for ln in (_HERE / "testdata" / name).read_bytes().decode().split("\n") if ln and ln[0] != "#"]


def _strlit_row(label, cls, src, oracle, tail=b"", err=""):
    """One pin: class byte (twin == oracle), refuse (oracle ok, twin 0 B), reject (oracle fails, twin 0 B), limit (oracle ok, twin bytes differ: a row),
    emitrej (oracle fails, twin bytes: legal for a type error (row TWIN-TC-REJECT) or a source with no byte 34 (a NOLIT row) only),
    bomb (a 100000-level source: the twin gives 0 B, no signal; the oracle is not asked, its outcome depends on its build and cost)."""
    status, got = twin_child(str(SO), src, False, tail)
    ok = {"byte": oracle is not None and got == oracle and got != b"", "refuse": oracle is not None and got == b"",
          "reject": oracle is None and got == b"", "limit": oracle is not None and got != b"" and got != oracle,
          "emitrej": oracle is None and got != b"" and (b'"' not in src or "error[type-check]" in err), "bomb": got == b""}.get(cls, False)
    if status != "ok" or not ok:
        print(f"FAIL: strlit {cls} {label}: twin {status} {len(got)} B oracle {len(oracle) if oracle is not None else 'rejects'}")
        return 1
    return 0


def strlit_twin():
    """STRLIT twin: pins (data) and the literal corpus; MLIR gives 0 B, no signal, for each literal program."""
    bad, pins, corpus = 0, _tsv("strlit_twin_pins.tsv", 4) + _tsv("strlit_twin_pins2.tsv", 4), _tsv("strlit_twin_corpus.tsv", 3)
    for name, cls, _row, text in pins:
        src, e = expand_pin(text), []
        bad += _strlit_row(name, cls, src, None if cls == "bomb" else oracle_mic3(src.decode(), None, e), b"", e[0] if e else "")
        if b'"' in src:  # R9 item 9 b: MLIR of each pin with byte 34 gives 0 B, no signal
            mst, mgot = twin_child(str(SO), src, True)
            if mst != "ok" or mgot:
                print(f"FAIL: strlit MLIR pin {name}: {mst}, {len(mgot)} B (want 0 B, no signal)")
                bad += 1
    for path, want, _row in corpus:
        src, e = (_HERE.parents[1] / path).read_bytes(), []
        bad += _strlit_row(path, want, src, oracle_mic3(src.decode(), _HERE.parents[1] / path, e), b"", e[0])
        mstat, mgot = twin_child(str(SO), src, True)
        if mstat != "ok" or mgot:
            print(f"FAIL: strlit MLIR {path}: {mstat}, {len(mgot)} B (want 0 B, no signal)")
            bad += 1
    # A quote byte at offset len of the source buffer (after the last byte) must not change a verdict: the width-0 EOF token.
    p03 = expand_pin(next(t for n, _c, _r, t in pins if n == "p03_empty_let"))
    bad += _strlit_row("p03_empty_let@tail34", "byte", p03, oracle_mic3(p03.decode()), b'"')
    mst, mgot = twin_child(str(SO), b"fn main() -> i64 { return 0; }\n", True, b'"')  # the width-0 test of slg_quote_tok, MLIR path
    if mst != "ok" or not mgot:
        print(f"FAIL: strlit MLIR of a module with no literal gave {mst}, {len(mgot)} B with a quote after the source (want bytes)")
        bad += 1
    if bad:
        print(f"FAIL: strlit twin {bad} bad rows")
        return 1
    print(f"PASS: strlit twin pins {len(pins)}/{len(pins)}, corpus {len(corpus)}/{len(corpus)}, MLIR refused {len(corpus)}/{len(corpus)} with no signal")
    return 0


def main():
    if not SO.exists():
        if os.environ.get("MINDC_SO"):
            print(f"ERROR: {SO} not found (MINDC_SO is set — refusing to skip)")
            return 1
        print(f"BLOCKED: {SO} not found (build libmindc_mind.so first)")
        return 1
    if not MINDC.exists():
        print(f"BLOCKED: oracle mindc not found at {MINDC}")
        return 1

    strlit_rc = strlit_twin()  # first: its children fork from a process that made no call into the .so (R8 item 11 d)
    library = compiler_library()
    src = single_unit(library).decode()
    dropped = library.count(b"\n") - src.count("\n")
    print(f"single unit: main.mind + parts, {dropped} intra-unit part imports dropped")
    if dropped < 1:
        print("FAIL: no part import dropped (the composition rule moved)")
        return 1
    oracle = oracle_mic3(src)
    if oracle is None:
        print("BLOCKED: oracle `mindc --emit-mic3 main.mind` produced no output")
        return 1
    try:
        nfn = nfn_mic3(src)
    except Exception as exc:  # noqa: BLE001 — surface any FFI/driver failure
        print(f"BLOCKED: nfn driver raised {exc!r}")
        return 1
    if not nfn:
        print("BLOCKED: nfn driver returned empty output (fail-closed)")
        return 1

    if nfn == oracle:
        print(
            f"PASS: whole-module mic@3 FLIP byte-identical "
            f"({len(nfn)} B) — nfn(main.mind) == mindc --emit-mic3"
        )
        rows_rc = record_binding_regressions() | strlit_rc
        return record_binding_refusal_pins() or rows_rc

    n = min(len(nfn), len(oracle))
    di = next((i for i in range(n) if nfn[i] != oracle[i]), n)
    print(
        f"FAIL: mic@3 flip diverges — nfn={len(nfn)} B oracle={len(oracle)} B, "
        f"first diff @ byte {di}"
    )
    lo = max(0, di - 8)
    print(f"   nfn   : {list(nfn[lo:di + 8])}")
    print(f"   oracle: {list(oracle[lo:di + 8])}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
