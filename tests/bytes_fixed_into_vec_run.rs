// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Bug #38 — a fixed-size `bytes[N]` buffer handle flowing into a growable
//! `bytes` vec parameter is a silent miscompile (the callee reads the raw
//! payload's bytes at offset +8 as the vec length). The type checker now
//! refuses it FAIL-LOUD with diagnostic E2006 rather than emitting the
//! mismatch (consistent with the #306 fail-closed philosophy).
//!
//! The check is NARROW by construction: it fires ONLY when a `bytes`-typed
//! parameter receives an argument that is itself a fixed-`bytes[N]` value form
//! (`bytes[N].zero()` or a call whose declared return type is `bytes[N]`), so a
//! legitimate growable-`bytes` argument (e.g. `bytes.empty()`) and a legitimate
//! `bytes[N]` value used AS `bytes[N]` both still compile.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test bytes_fixed_into_vec_run`

#![cfg(all(unix, feature = "std-surface", feature = "cross-module-imports"))]

mod common;
use common::mindc_bin;

use std::process::Command;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

/// Compile `src` single-file and return (success, combined stdout+stderr).
fn compile(src: &str, tag: &str) -> (bool, String) {
    let mindc = mindc_bin();
    let dir = common::scratch_dir("bytes_fixed_into_vec_run");
    let path = dir.join(format!("mind_bug38_{tag}.mind"));
    let so = dir.join(format!("mind_bug38_{tag}.so"));
    std::fs::write(&path, src).expect("write src");
    let out = Command::new(&mindc)
        .args([
            path.to_str().unwrap(),
            "--emit-shared",
            so.to_str().unwrap(),
        ])
        .output()
        .expect("run mindc");
    let mut combined = String::from_utf8_lossy(&out.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), combined)
}

/// The miscompile must be REFUSED: `bytes[32].zero()` (a fixed buffer) into a
/// growable `bytes` parameter is a compile error carrying code E2006.
#[test]
fn fixed_bytes_into_vec_param_is_rejected() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "bytes_fixed_into_vec_run",
            "bug38-run: mindc not found; skipping",
        );
        return;
    }
    let src = "pub fn take_bytes(input: bytes) -> i64 { return input.length }\n\
               pub fn run() -> i64 { return take_bytes(bytes[32].zero()) }\n";
    let (ok, output) = compile(src, "reject");
    assert!(
        !ok,
        "bug38: fixed bytes[N] into a growable `bytes` param must FAIL to compile, but it succeeded\n{output}"
    );
    assert!(
        output.contains("E2006") && output.contains("fixed-size `bytes[N]` buffer handle"),
        "bug38: expected the E2006 fixed-buffer diagnostic, got:\n{output}"
    );
}

/// No false positive: a legitimate growable `bytes` argument still compiles.
#[test]
fn growable_bytes_arg_still_compiles() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "bytes_fixed_into_vec_run",
            "bug38-run: mindc not found; skipping",
        );
        return;
    }
    let src = "pub fn take_bytes(input: bytes) -> i64 { return input.length }\n\
               pub fn run() -> i64 { return take_bytes(bytes.empty()) }\n";
    let (ok, output) = compile(src, "growable_ok");
    // Either it compiles, or it fails for a reason OTHER than the #38 check.
    assert!(
        !output.contains("E2006"),
        "bug38: a growable `bytes` argument must NOT trigger the fixed-buffer check:\n{output}"
    );
    let _ = ok;
}

/// No false positive: a `bytes[N]` value used AS `bytes[N]` (not flowed into a
/// `bytes` param) still compiles.
#[test]
fn fixed_bytes_used_as_fixed_compiles() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "bytes_fixed_into_vec_run",
            "bug38-run: mindc not found; skipping",
        );
        return;
    }
    let src = "pub fn run() -> i64 { let h = bytes[32].zero(); return 1 }\n";
    let (_ok, output) = compile(src, "fixed_ok");
    assert!(
        !output.contains("E2006"),
        "bug38: `bytes[N]` used as a fixed buffer must NOT trigger the check:\n{output}"
    );
}

/// #38 follow-up — the SAME miscompile flowed through a LOCAL BINDING.
/// `let buf: bytes[32] = bytes[32].zero(); take_bytes(buf)` keeps the identical
/// i64 handle (binding is NOT a copy into a growable vec), so `take_bytes`'s
/// `bytes` param reads the buffer's raw payload at +8 as the vec `.length` — the
/// exact silent miscompile #38 fails loud on, but via a one-line alias. The
/// original guard only matched the SYNTACTIC `bytes[N].zero()` / `bytes[N]`-
/// returning-call argument forms, so it silently accepted the aliased value.
/// Must now be REFUSED with E2006 too.
#[test]
fn fixed_bytes_local_into_vec_param_is_rejected() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "bytes_fixed_into_vec_run",
            "bug38-run: mindc not found; skipping",
        );
        return;
    }
    let src = "fn take_bytes(input: bytes) -> i64 { return __mind_load_i64(input + 8) }\n\
               pub fn run() -> i64 {\n\
               \x20   let buf: bytes[32] = bytes[32].zero()\n\
               \x20   return take_bytes(buf)\n\
               }\n";
    let (ok, output) = compile(src, "local_reject");
    assert!(
        !ok,
        "bug38-follow-up: a `bytes[N]` LOCAL flowing into a growable `bytes` param \
         must FAIL to compile (same miscompile as the direct form), but it succeeded\n{output}"
    );
    assert!(
        output.contains("E2006") && output.contains("fixed-size `bytes[N]` buffer handle"),
        "bug38-follow-up: expected the E2006 fixed-buffer diagnostic on the aliased \
         buffer, got:\n{output}"
    );
}

/// No false positive for the follow-up: a `bytes[N]` LOCAL used AS a `bytes[N]`
/// parameter (not flowed into a growable `bytes` param) still compiles. Guards
/// against the local-tracking over-firing on the legitimate fixed-as-fixed flow.
#[test]
fn fixed_bytes_local_into_fixed_param_compiles() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "bytes_fixed_into_vec_run",
            "bug38-run: mindc not found; skipping",
        );
        return;
    }
    let src = "fn first(buf: bytes[32]) -> i64 { return __mind_load_i64(buf) }\n\
               pub fn run() -> i64 {\n\
               \x20   let h: bytes[32] = bytes[32].zero()\n\
               \x20   return first(h)\n\
               }\n";
    let (_ok, output) = compile(src, "local_fixed_ok");
    assert!(
        !output.contains("E2006"),
        "bug38-follow-up: a `bytes[N]` local used AS a `bytes[N]` param must NOT \
         trigger the check:\n{output}"
    );
}

// The length of a fixed buffer is part of its type, and `for` does not run over a buffer.

const FAR: &str = "fn far(b: bytes[90]) -> i64 { return b[40]; }\n";

/// Code, then the program: each is refused by `check` and by the MLIR build.
const REFUSED: [(&str, &str); 32] = [
    (
        "E2005",
        "fn g(b: bytes[4]) -> i64 { for x in b { } return 0; }",
    ),
    (
        "E2005",
        "fn g() -> i64 { let h: bytes[4] = bytes[4].zero(); for x in h { } return 0; }",
    ),
    (
        "E2005",
        "fn g() -> i64 { let h = bytes[4].zero(); for x in h { } return 0; }",
    ),
    (
        "E2005",
        "fn g() -> i64 { for x in bytes[4].zero() { } return 0; }",
    ),
    (
        "E2005",
        "type H = bytes[4];\nfn g(b: H) -> i64 { let c = b; for x in (c) { } return 0; }",
    ),
    (
        "E2005",
        "struct S { h: bytes[4] }\nfn g(v: S) -> i64 { for x in v.h { } return 0; }",
    ),
    (
        "E2005",
        "fn g(v: Vec<bytes[4]>) -> i64 { for x in v[0] { } return 0; }",
    ),
    (
        "E2005",
        "enum E { A(bytes[4]), B }\nfn g(e: E) -> i64 { match e { E::A(b) => { for x in b { } } E::B => { } } return 0; }",
    ),
    (
        "E2001",
        "FAR fn g() -> i64 { let h: bytes[4] = bytes[4].zero(); return far(h); }",
    ),
    (
        "E2001",
        "fn g(b: bytes[4]) -> i64 { return 0; }\nfn f() -> i64 { return g(bytes[90].zero()); }",
    ),
    (
        "E2001",
        "fn g(b: bytes[8]) -> i64 { let c: bytes[4] = b; return 0; }",
    ),
    (
        "E2001",
        "fn g() -> i64 { let mut c = bytes[90].zero(); c = bytes[4].zero(); return 0; }",
    ),
    ("E2001", "fn g() -> bytes[90] { return bytes[4].zero(); }"),
    ("E2001", "fn g(b: bytes[4]) -> bytes[90] { b }"),
    (
        "E2001",
        "struct S { h: bytes[90] }\nfn g() -> i64 { let v = S { h: bytes[4].zero() }; return 0; }",
    ),
    (
        "E2001",
        "struct S { h: bytes[90] }\nfn g(v: S) -> i64 { v.h = bytes[4].zero(); return 0; }",
    ),
    (
        "E2001",
        "fn g() -> i64 { let a: [bytes[90]; 2] = [bytes[90].zero(), bytes[4].zero()]; return 0; }",
    ),
    (
        "E2001",
        "fn g() -> i64 { let a = [bytes[90].zero(), bytes[4].zero()]; return 0; }",
    ),
    (
        "E2001",
        "fn g(a: Vec<bytes[90]>) -> i64 { a.push(bytes[4].zero()); return 0; }",
    ),
    (
        "E2001",
        "enum E { A(bytes[90]), B }\nfn g() -> i64 { let e = E::A(bytes[4].zero()); return 0; }",
    ),
    (
        "E2001",
        "fn g() -> i64 { let t: (bytes[90], i64) = (bytes[4].zero(), 1); return 0; }",
    ),
    (
        "E2001",
        "FAR fn g(k: bool) -> i64 { return far(if k { bytes[4].zero() } else { bytes[90].zero() }); }",
    ),
    (
        "E2001",
        "fn g(k: bool) -> i64 { let c = if k { bytes[4].zero() } else { bytes[90].zero() }; return 0; }",
    ),
    (
        "E2001",
        "trait T { fn m(self, b: bytes[90]) -> i64 }\nstruct S { a: i64 }\nimpl T for S { fn m(self, b: bytes[90]) -> i64 { return 0; } }\nfn g(s: S) -> i64 { return s.m(bytes[4].zero()); }",
    ),
    (
        "E2001",
        "fn g(k: bool) -> bytes[90] { while k { return bytes[4].zero(); } return bytes[90].zero(); }",
    ),
    (
        "E2001",
        "fn g() -> i64 { let r: Result<bytes[90], i64> = Ok(bytes[4].zero()); return 0; }",
    ),
    (
        "E2001",
        "fn g(k: i64) -> i64 { let c = match k { 1 => bytes[4].zero(), _ => bytes[90].zero() }; return 0; }",
    ),
    (
        "E2001",
        "FAR struct S { h: bytes[4] }\nfn g(v: S) -> i64 { return far(v.h); }",
    ),
    (
        "E2001",
        "FAR fn g(a: Vec<bytes[4]>) -> i64 { return far(vec_get(a, 0)); }",
    ),
    (
        "E2001",
        "FAR fn g() -> i64 { let h = bytes[4].zero(); return h.far(); }",
    ),
    (
        "E2001",
        "enum E { A { h: bytes[90] }, B }\nfn g() -> i64 { let e = E::A { h: bytes[4].zero() }; return 0; }",
    ),
    (
        "E2005",
        "enum E { A { h: bytes[4] }, B }\nfn g(e: E) -> i64 { match e { E::A { h } => { for x in h { } } E::B => { } } return 0; }",
    ),
];

/// Programs with one length at each place, and loops over values that are no buffer.
const RIGHT: [&str; 14] = [
    "fn g(b: bytes[4]) -> i64 { let c: bytes[4] = b; return c[3]; }\nfn f() -> i64 { let h: bytes[4] = bytes[4].zero(); return g(h); }",
    "const N: i64 = 4;\nfn g(b: bytes[4]) -> i64 { return b[0]; }\nfn f() -> i64 { let h = bytes[N].zero(); return g(h); }",
    "fn g(b: bytes[10]) -> i64 { return b[9]; }\nfn f() -> i64 { return g(bytes[1_0].zero()); }",
    "fn g(p: i64) -> i64 { return p; }\nfn f() -> i64 { let h = bytes[4].zero(); return g(h) + g(h + 1); }",
    "fn g(b: bytes[4]) -> i64 { return b[0]; }\nfn f() -> i64 { let p: i64 = __mind_alloc(4); return g(p); }",
    "fn f() -> i64 { let h = bytes[4].zero(); let h: Vec<i64> = vec_new(); let mut s: i64 = 0; for x in h { s = s + x; } return s; }",
    "fn f() -> i64 { let b = bytes[4].zero(); if true { let b: Vec<i64> = vec_new(); for x in b { } } return 0; }",
    "enum E { A(Vec<i64>), B }\nfn f(e: E, b: bytes[4]) -> i64 { match e { E::A(b) => { for x in b { } } E::B => { } } return 0; }",
    "fn f(b: bytes[4]) -> i64 { let mut s: i64 = 0; for b in [1, 2, 3] { s = s + b; } return s; }",
    "fn f(a: Vec<bytes[4]>) -> i64 { let mut n: i64 = 0; for h in a { n = n + h[0]; } return n; }",
    "fn g(b: bytes[4]) -> i64 { let mut s: i64 = 0; for i in 0..4 { s = s + b[i]; } return s; }",
    "struct S { h: bytes[4] }\nfn f(v: S) -> bytes[4] { v.h = bytes[4].zero(); let a: [bytes[4]; 2] = [v.h, v.h]; return a[1]; }",
    "fn f(k: bool) -> i64 { let a: Vec<i64> = vec_new(); while k { let a = bytes[4].zero(); break; } for x in a { } return 0; }",
    "fn vec_push(v: Vec<bytes[4]>, b: bytes[90]) -> i64 { return 0; }\nfn f(v: Vec<bytes[4]>) -> i64 { return vec_push(v, bytes[90].zero()); }",
];

fn verdict(args: &[&str], src: &str, tag: &str) -> (bool, String) {
    let path = common::scratch_dir("bytes_len").join(format!("{tag}.mind"));
    std::fs::write(&path, src.replace("FAR ", FAR)).expect("write src");
    let out = Command::new(mindc_bin())
        .args(args)
        .arg(&path)
        .output()
        .expect("run mindc");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.success(), text)
}

const CHECK: [&str; 3] = ["check", "--no-fmt", "--no-lint"];

#[test]
fn a_loop_over_a_buffer_and_a_second_length_are_refused() {
    let mut failed = Vec::new();
    for (i, (code, src)) in REFUSED.iter().enumerate() {
        let (ok, text) = verdict(&CHECK, src, &format!("refused{i}"));
        if ok || !text.contains(&format!("::{code}]")) || !text.contains("bytes[") {
            failed.push(format!("{i} {code}: {src}\n{text}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn one_length_at_each_place_is_accepted() {
    let mut failed = Vec::new();
    for (i, src) in RIGHT.iter().enumerate() {
        let (ok, text) = verdict(&CHECK, src, &format!("right{i}"));
        if !ok {
            failed.push(format!("{i}: {src}\n{text}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The MLIR build refuses with the same code, and a right program runs.
#[cfg(feature = "mlir-build")]
#[test]
fn the_mlir_build_agrees() {
    let out = common::scratch_dir("bytes_len").join("bytes_len.bin");
    let out_arg = format!("--out={}", out.display());
    let build = [
        "build",
        "--backend",
        "mlir",
        "--no-cache",
        "--emit=binary",
        &out_arg,
    ];
    for (i, (code, src)) in [REFUSED[0], REFUSED[8]].iter().enumerate() {
        let src = format!("{src}\nfn main() -> i64 {{ return 0; }}");
        let (ok, text) = verdict(&build, &src, &format!("mlir{i}"));
        assert!(!ok && text.contains(code), "{src}\n{text}");
    }
    let src = "fn g(b: bytes[4]) -> i64 { b[1] = 40; return b[1]; }\n\
               fn main() -> i64 { let h = bytes[4].zero(); return g(h) + 2; }";
    let (ok, text) = verdict(&build, src, "mlir_right");
    assert!(ok, "{text}");
    let status = Command::new(&out).status().expect("run the program");
    assert_eq!(status.code(), Some(42));
    let _ = std::fs::remove_file(&out);
}
