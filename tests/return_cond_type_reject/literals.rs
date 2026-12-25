// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A whole-number literal in an `f64` place is the float; an integer value there is refused.

#[cfg(all(feature = "std-surface", feature = "mlir-build"))]
use super::build_out;
use super::{check_out, write_tmp};

#[test]
fn int_return_from_float_fn_rejected() {
    // E2010, the previously-missing direction: `fn g(n: i64) -> f64 { return n }`.
    let bad = write_tmp(
        "mind_ret_int_into_float_bad.mind",
        "pub fn g(n: i64) -> f64 {\n\
         \x20   return n\n\
         }\n",
    );
    let out = check_out(&bad);
    assert!(
        out.contains("E2010"),
        "int return from float fn not rejected (late mlir-opt failure); out: {out}"
    );
    let good = write_tmp(
        "mind_ret_literal_into_float_ok.mind",
        "pub fn g() -> f64 {\n\x20   return 5\n}\n",
    );
    let out = check_out(&good);
    assert!(
        !out.contains("E2010"),
        "`return 5` from an f64 function rejected: {out}"
    );
}

#[test]
fn let_float_ann_int_value_rejected() {
    let bad = write_tmp(
        "mind_let_float_int_bad.mind",
        "pub fn bad() -> i64 {\n\
         \x20   let n: i64 = 5\n\
         \x20   let x: f64 = n\n\
         \x20   return 0\n\
         }\n",
    );
    let out = check_out(&bad);
    assert!(
        out.contains("E2015"),
        "an integer value in an f64 `let` not rejected; out: {out}"
    );
    // A whole-number literal in an `f64` place is the float.
    let good = write_tmp(
        "mind_let_float_literal_ok.mind",
        "pub fn good() -> i64 {\n\x20   let x: f64 = 5\n\x20   return 0\n}\n",
    );
    let out = check_out(&good);
    assert!(!out.contains("E2015"), "`let x: f64 = 5` rejected: {out}");
}

#[cfg(all(feature = "std-surface", feature = "mlir-build"))]
#[test]
fn method_arg_int_into_float_param_rejected() {
    // `s.scale(n)`: an integer value into an `f64`-declared method param. The lifted
    // free fn is `sc_scale(self: Sc, k: f64)`; arg 0 (`n` → Int) vs param 1
    // (`f64` → Float) mismatch → E2027 at the type-check phase of the build,
    // returned before `mlir-opt` ever runs.
    let bad = write_tmp(
        "mind_method_arg_int_into_f64.mind",
        "struct Sc { tag: i64 }\n\
         trait Scale {\n\
         \x20   fn scale(self, k: f64) -> f64\n\
         }\n\
         impl Scale for Sc {\n\
         \x20   fn scale(self, k: f64) -> f64 {\n\
         \x20       return k\n\
         \x20   }\n\
         }\n\
         pub fn bad(n: i64) -> f64 {\n\
         \x20   let s = Sc { tag: 0 }\n\
         \x20   return s.scale(n)\n\
         }\n",
    );
    let out = build_out(&bad);
    assert!(
        out.contains("E2027"),
        "integer `n` into `f64` method param NOT rejected E2027 (method-call \
         arg class check missing on the build path): {out}"
    );
    // The literal `2` is the float there.
    let good = write_tmp(
        "mind_method_arg_literal_into_f64.mind",
        "struct Sc { tag: i64 }\n\
         trait Scale {\n\
         \x20   fn scale(self, k: f64) -> f64\n\
         }\n\
         impl Scale for Sc {\n\
         \x20   fn scale(self, k: f64) -> f64 {\n\
         \x20       return k\n\
         \x20   }\n\
         }\n\
         pub fn good() -> f64 {\n\
         \x20   let s = Sc { tag: 0 }\n\
         \x20   return s.scale(2)\n\
         }\n",
    );
    let out = build_out(&good);
    assert!(!out.contains("E2027"), "`s.scale(2)` rejected: {out}");
}
