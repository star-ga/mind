#!/usr/bin/env python3
"""general_float_netverify.py — GENERAL-path f64 value battery (B0 gate lift).

Rung 4 (`58df26aa`) fail-closed EVERY user float out of the general whole-
program driver (`selftest_native_elf_hb_from_tokens`) because the path leaked:
the parser silently DROPPED `as i64` (so `(f as i64)+5` became the mixed binop
`f+5`, whose GP fall-through added raw IEEE-754 bits — exit 5, not 7), and the
entry epilogue consumed rax while a float return sat in xmm0 (`return 1.5`
exited 0, the low byte of the movabs'd bits).

This harness locks the LIFT: the f64 shapes the dedicated fp tier already
proved (float lets/arith/compares/params/calls/returns) now compile through the
GENERAL driver and RUN to the correct value — `f as i64` with full SATURATING
Rust-`as` semantics (in-range trunc, +ovf->INT64_MAX, NaN->0, matching the MLIR
path's emit_saturating_fp_to_i64), and a float-returning entry exits
trunc(result) (cvttsd2si, the dedicated-tier scaffold convention). Every float
shape still outside the sound tier MUST refuse 0B — the two historical leak
values (5 and 0) must never reappear.

Usage: MINDC_SO=<built .so> python3 examples/mindc_mind/general_float_netverify.py
"""
import ctypes
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
from _selfhost_sources import core_limit_argv  # noqa: E402

SO = os.environ.get("MINDC_SO")
if not SO or not pathlib.Path(SO).exists():
    print(f"SKIP: MINDC_SO not set / not found ({SO})")
    sys.exit(0)

lib = ctypes.CDLL(SO)
lib.selftest_native_elf_h.restype = ctypes.c_int64
lib.selftest_native_elf_h.argtypes = [ctypes.c_int64] * 3
_rd = lambda a, o=0: ctypes.cast(a + o, ctypes.POINTER(ctypes.c_int64))[0]


def emit(src: str) -> bytes:
    b = ctypes.create_string_buffer(src.encode(), len(src.encode()) + 4096)
    h = ctypes.create_string_buffer(bytes(32), 32)
    es = lib.selftest_native_elf_h(
        ctypes.cast(b, ctypes.c_void_p).value, len(src.encode()),
        ctypes.cast(h, ctypes.c_void_p).value)
    sh = _rd(es, 0)
    ln = _rd(sh, 8)
    return ctypes.string_at(_rd(sh, 0), ln) if ln > 0 else b""


def run(src: str):
    e = emit(src)
    if not e:
        return ("0B", None)
    p = pathlib.Path(os.path.join(tempfile.mkdtemp(), "artifact"))
    p.write_bytes(e)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    try:
        return ("OK", subprocess.run(core_limit_argv([str(p)]), timeout=10).returncode)
    finally:
        try:
            p.unlink()
        except OSError:
            pass


def M(body: str) -> str:
    return "fn main()->i64{ %s }" % body


# (label, source, want exit) — general-path f64 shapes MUST run VALUE-correct.
SUPPORTED = [
    # THE two historical leak probes (pre-rung-4 fail-OPEN values 5 and 0):
    ("cast+add leak probe (was 5)", M("let f:f64=2.0; return (f as i64) + 5;"), 7),
    ("cast+add trunc 2.5", M("let f:f64=2.5; return (f as i64) + 5;"), 7),
    ("float in int return, by a cast", M("return 1.5 as i64;"), 1),
    ("float-returning main", "fn main()->f64{ return 1.5; }", 1),
    ("float arith chain", M("let f:f64=1.5; let g:f64=f+2.0; return (g as i64);"), 3),
    ("float div", M("let f:f64=7.0; let g:f64=f/2.0; return (g as i64);"), 3),
    ("float param + call + cast",
     "fn add1(x:f64)->f64{ return x+1.0; }\nfn main()->i64{ let r:f64=add1(2.5); return (r as i64); }", 3),
    ("float compare cond", M("let f:f64=2.5; if f < 3.0 { return 42; } return 7;"), 42),
    ("float neg trunc", M("let f:f64=0.0-2.5; return (f as i64) + 10;"), 8),
    ("value-if float init", M("let r:f64 = if 1 < 2 { 1.5 } else { 2.5 }; return (r as i64);"), 1),
    # SATURATING `as i64` edges (Rust-`as`/trunc_sat, the MLIR-pinned semantics):
    ("sat +ovf -> INT64_MAX", M("let a:f64=65536.0; let b:f64=a*a; let c:f64=b*b; return (c as i64);"), 255),
    ("sat NaN -> 0", M("let z:f64=0.0; let n:f64=z/z; return (n as i64);"), 0),
    ("sat -ovf -> INT64_MIN", M("let a:f64=65536.0; let b:f64=a*a; let c:f64=0.0-b*b; return (c as i64);"), 0),
    # coexistence + regression of the new width-64 cast node on INT sources:
    ("float let unused", M("let f:f64=2.0; return 5;"), 5),
    ("float in sep fn", "fn h()->i64{ let f:f64=1.5; return 0; }\nfn main()->i64{ return h(); }", 0),
    ("f64 struct field decl only", "struct F { a: f64 }\nfn main()->i64{ return 0; }", 0),
    ("int as i64 identity", M("let x:i64=41; return (x as i64) + 1;"), 42),
    # int -> f64 WIDENING cast `x as f64` (cvtsi2sd): value round-trips AND the
    # FLOAT dtype tag routes a downstream float op through SSE2, not the GP int
    # path. These are the only fixtures that exercise the emit arm added at
    # main.mind ~26096 (every other f64 fixture uses a float LITERAL, which
    # lowers through the const path, not cvtsi2sd).
    ("int as f64 round-trip (3)", M("let x:i64=3; let f:f64=x as f64; return (f as i64);"), 3),
    ("int as f64 then float add", M("let x:i64=2; let f:f64=x as f64; let g:f64=f+1.5; return (g as i64);"), 3),
    ("float let + int while", M("let f:f64=1.0; let mut c:i64=0; while c < 2 { c = c + 1; } return c;"), 2),
    # big-but-representable literals (<= 18 integer-content digits stay EXACT;
    # value-proving division so a wrong bit pattern cannot sneak through):
    ("2^52 literal exact (2^52/2^46=64)",
     M("let f:f64=4503599627370496.0; let g:f64=f/70368744177664.0; return (g as i64);"), 64),
    ("2^53 literal exact (2^53/2^46=128)",
     M("let f:f64=9007199254740992.0; let g:f64=f/70368744177664.0; return (g as i64);"), 128),
]

# W8b: literals the dyadic-only builder used to refuse now lower to their
# correctly rounded binary64 bits (exact bignum dec2flt in nb_float_lit_bits), so
# they moved from REFUSED to value-checked: 0.1 truncates to 0; >= 2^63 saturates
# to INT64_MAX (exit 255); the compare reads the exact 2^63 value.
SUPPORTED += [
    ("non-dyadic float literal", M("let f:f64=0.1; return (f as i64);"), 0),
    ("2^63 literal", M("let f:f64=9223372036854775808.0; return (f as i64);"), 9223372036854775807),
    ("2^64 literal", M("let f:f64=18446744073709551616.0; return (f as i64);"), 9223372036854775807),
    ("1e19 literal", M("let f:f64=1e19; return (f as i64);"), 9223372036854775807),
    ("2^63 literal in compare", M("let f:f64=9223372036854775808.0; if f > 1.0 { return 7; } return 8;"), 7),
]

# Every NaN whose bits a program can see is 0x7FF8000000000000, whatever made it and wherever its
# bits show; every other value keeps its bits. P is a NaN with a payload, Q the same with the sign.
# SEE(x) names the places; exit 7 = the wanted bits, 8 = other bits.
CANON, P, Q = 0x7FF8000000000000, 9221440491277516971, "(0 - 1688849860263645)"
NAN_MADE = {"0/0": "z/z", "0/0 literal": "0.0/0.0", "inf-inf": "one/z - one/z", "0*inf": "z*(one/z)", "0-NaN": "z - z/z",
            "-NaN": "-(z/z)", "sqrt(-1)": "sqrt(z - one)", "payload": f"__mind_bits_to_f64({P}+i)", "signed": f"__mind_bits_to_f64({Q}+i)",
            "signalling": "__mind_bits_to_f64(9219994337134247937+i)", "payload + 0": f"__mind_bits_to_f64({P}+i) + z",
            "ints 0/0": "(i as f64)/(i as f64)", "cast of payload + 0": f"(__mind_bits_to_f64({P}+i) + z) as f64"}
SEE = {"to bits": ("", "", "__mind_f64_to_bits({})"),
       "store": ("", "__mind_store_i64(p, {}); ", "__mind_load_i64(p)"),
       "store as a value": ("", "let u:i64=__mind_store_i64(p, {}); ", "__mind_load_i64(p) + u"),
       "array cell": ("", "let a=[2.0, {}]; ", "__mind_load_i64((a as i64) + 8)"),
       "field cell": ("struct S { i: i64, x: f64 } ", "let s:S=S { i: 1, x: {} }; ", "__mind_load_i64(s + 8)"),
       "loaded element": ("", "let a=[z, {}]; ", "__mind_f64_to_bits(a[1])"),
       "argument": ("fn g(x:f64)->i64{ return __mind_f64_to_bits(x); } ", "", "g({})")}


def bits_row(label, want, head, body, expr):
    return (label, head + "fn main()->i64{ let p:i64=__mind_alloc(16); __mind_store_i64(p, 0); let i:i64=__mind_load_i64(p); "
            f"let z:f64=__mind_bits_to_f64(i); let one:f64=1.0; {body}if {expr} == {want} {{ return 7; }} return 8; }}", 7)


SUPPORTED += [bits_row(f"NaN bits, {made}, {see}", CANON, h, b.replace("{}", src), e.replace("{}", src))
              for made, src in NAN_MADE.items() for see, (h, b, e) in SEE.items()]
SUPPORTED += [
    bits_row("NaN bits, a payload in a cell, loaded and stored", CANON, "",
             f"let c=[z, z]; __mind_store_i64(c as i64, {P}); let d=[c[0], c[1]]; ", "__mind_load_i64(d as i64)"),
    bits_row("NaN bits, an integer cell keeps them", P, "", f"__mind_store_i64(p, {P}+i); ", "__mind_load_i64(p)"),
    bits_row("-inf keeps its bits", "(0 - 4503599627370496)", "", "", "__mind_f64_to_bits(0.0 - one/z)"),
    bits_row("-x of 0.0 is -0.0", "(0 - 9223372036854775807 - 1)", "", "let n:f64=-z; ", "__mind_f64_to_bits(n)"),
    bits_row("-(-x) of 0.0 is 0.0", 0, "", "let n:f64=-z; ", "__mind_f64_to_bits(-n)"),
    bits_row("elements from names add as f64", 4615063718147915776, "", "let a=[one, one + 1.5]; ", "__mind_f64_to_bits(a[0] + a[1])"),
    ("float % float", M("let f:f64=5.5; let g:f64=f % 2.0; return (g * 10.0) as i64;"), 15),
    ("float % float has the sign of the left side", M("let f:f64=0.0 - 5.5; let g:f64=f % 2.0; return (g * 10.0) as i64 + 100;"), 85),
    ("float % 0.0 is a NaN", M("let f:f64=5.5; let g:f64=f % 0.0; if g != g { return 7; } return 1;"), 7),
    ("narrowing cast of float", M("let f:f64=2.5; return (f as i8) as i64;"), 2),
    ("narrowing cast of a float out of range", M("let f:f64=300.7; let g:f64=0.0 - f; return (f as i8) as i64 + (g as i8) as i64 + 8;"), 7),
    ("as f64 of float source", M("let f:f64=1.5; let g:f64=f as f64; return (g * 4.0) as i64;"), 6),
    # the step on 40,000 bit patterns (a random one, then the same with the exponent of an infinity or a NaN) against integers
    ("the NaN step against integers", M("let mut x:i64=88172645463325252; let mut bad:i64=0; let mut n:i64=0; "
                                        "while n < 20000 { x = x ^ (x << 13); x = x ^ ((x >> 7) & 144115188075855871); x = x ^ (x << 17); "
                                        "bad = bad + stepped(x) + stepped((x | 9218868437227405312) & (0 - 1 - (n & 1) * 4503599627370495)); n = n + 1; } "
                                        "if bad == 0 { return 7; } return 1;")
     + " fn stepped(x: i64) -> i64 { let m: i64 = x & 9223372036854775807; let y: i64 = __mind_f64_to_bits(__mind_bits_to_f64(x)); "
       "if m > 9218868437227405312 { if y == 9221120237041090560 { return 0; } return 1; } if y == x { return 0; } return 1; }", 7),
    # an array of f64 passed on as a value is its address, an integer
    ("bits_to_f64 of an array address", M("let a=[1.5, 2.0]; let x=__mind_bits_to_f64(a); if __mind_f64_to_bits(x) == a as i64 { return 7; } return 8;"), 7),
    ("pointer cast of an array address", M("let a=[1.5, 2.0]; let p:i64=a; let q=p as *const i64; return 7;"), 7),
]

# A whole array of f64 keeps the class of its elements through a name, an assignment, a parameter and a value-if.
SUPPORTED += [
    ("a whole f64 array is assigned from a literal",
     "fn main() -> i64 { let mut a: [f64; 2] = [1.5, 2.5]; a = [3.5, 4.5]; return (a[0] + a[1]) as i64; }", 8),
    ("a whole f64 array is assigned from a name",
     "fn main() -> i64 { let mut a: [f64; 2] = [1.5, 2.5]; let b: [f64; 2] = [3.5, 4.5]; a = b; return (a[0] + a[1]) as i64; }", 8),
    ("an f64 array with no declared type is assigned",
     "fn main() -> i64 { let mut a = [1.5, 2.5]; a = [3.5, 4.5]; return (a[0] + a[1]) as i64; }", 8),
    ("an f64 array is assigned in a branch",
     "fn f(c: i64) -> i64 { let mut a: [f64; 2] = [1.5, 2.5]; if c == 1 { a = [3.5, 4.5]; } return (a[0] + a[1]) as i64; } fn main() -> i64 { return f(1); }", 8),
    ("an f64 array comes from a value-if",
     "fn f(c: i64) -> i64 { let a: [f64; 2] = if c == 1 { [3.5, 4.5] } else { [1.5, 2.5] }; return (a[0] + a[1]) as i64; } fn main() -> i64 { return f(1); }", 8),
    ("a second name of an f64 array",
     "fn main() -> i64 { let a: [f64; 2] = [1.5, 2.5]; let b = a; return (b[0] + b[1]) as i64; }", 4),
    ("a second typed name of an f64 array",
     "fn main() -> i64 { let a: [f64; 2] = [1.5, 2.5]; let b: [f64; 2] = a; return (b[0] + b[1]) as i64; }", 4),
    ("an f64 array is a parameter",
     "fn f(a: [f64; 2]) -> i64 { return (a[0] + a[1]) as i64; } fn main() -> i64 { let b: [f64; 2] = [1.5, 2.5]; return f(b); }", 4),
    ("an f64 array literal is an argument",
     "fn f(a: [f64; 2]) -> i64 { return (a[0] + a[1]) as i64; } fn main() -> i64 { return f([1.5, 2.5]); }", 4),
    ("a function of an f64 array returns f64",
     "fn f(a: [f64; 2]) -> f64 { return a[0] + a[1]; } fn main() -> i64 { let b: [f64; 2] = [1.5, 2.5]; return f(b) as i64; }", 4),
    ("an assigned f64 array is read by a loop index",
     "fn main() -> i64 { let mut a: [f64; 2] = [1.5, 2.5]; a = [3.5, 4.5]; let mut s: f64 = 0.0; for i in 0..2 { s = s + a[i]; } return s as i64; }", 8),
    ("an i64 array hides an f64 array",
     "fn main() -> i64 { let a: [f64; 2] = [1.5, 2.5]; let c: i64 = 1; if c == 1 { let a: [i64; 2] = [1, 2]; return a[0] + a[1]; } return a[0] as i64; }", 3),
]

NAN_STEP = bytes.fromhex("4989C2 490FBAF23F 49BB000000000000F07F 4D39DA 7E0A 48B8000000000000F87F")

# (label, source) — float shapes OUTSIDE the sound tier MUST refuse 0B.
REFUSED = [
    ("mixed float+int binop", M("let f:f64=2.0; return f + 5;")),
    ("f32 let", M("let f:f32=1.5; return 1;")),
    ("mixed float % int", M("let f:f64=2.0; return f % 2;")),
    ("a float is no i64 result", M("let f:f64=2.5; return f;")),
    ("bare float if cond", M("let f:f64=1.5; if f { return 1; } return 2;")),
    ("bare float while cond", M("let f:f64=1.5; while f { return 0; } return 1;")),
]


def main() -> int:
    fails = 0
    print("== SUPPORTED general-path f64 shapes (MUST run VALUE-correct) ==")
    for lbl, src, want in SUPPORTED:
        st, rc = run(src)
        ok = st == "OK" and rc == (want & 0xFF)
        fails += 0 if ok else 1
        detail = f"exit {rc}" if st == "OK" else st
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}: {detail} want {want & 0xFF}")
    # the NaN step (nbn_rax) is an integer test: the image holds its bytes once and no ucomisd (66 0F 2E)
    image = emit(M("let z:f64=0.0; return __mind_f64_to_bits(z/z);"))
    ok = image.count(NAN_STEP) == 1 and b"\x66\x0f\x2e" not in image
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'}  the NaN step is an integer test")
    print("== REFUSED float shapes (MUST fail-closed to 0B, never wrong bytes) ==")
    for lbl, src in REFUSED:
        st, rc = run(src)
        ok = st == "0B"
        fails += 0 if ok else 1
        print(f"  {'PASS' if ok else 'FAIL'}  {lbl}: {'0B refused' if ok else f'LEAK ({st},{rc})'}")
    if fails:
        print(f"FAIL: {fails} general-path float violation(s)")
        return 1
    print("ALL PASS  (general-path f64: supported shapes value-correct, unsupported refuse 0B)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
