// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A whole number written in a float place is that float. Where the type does not hold the
//! number exactly, the check names both numbers; a truth value there is refused.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test whole_number_in_a_float_place`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "whole_number_in_a_float_place";

/// The places of an `f64`; `{N}` is the number.
const PLACES: &[(&str, &str)] = &[
    ("local", "fn main() -> i64 { let z: f64 = {N}; return 0; }"),
    (
        "argument",
        "fn f(x: f64) -> i64 { return 0; }\nfn main() -> i64 { return f({N}); }",
    ),
    (
        "field",
        "struct P { x: f64 }\nfn main() -> i64 { let p = P { x: {N} }; return 0; }",
    ),
    (
        "result",
        "fn f() -> f64 { return {N}; }\nfn main() -> i64 { let z = f(); return 0; }",
    ),
];

fn check(stem: &str, src: &str, number: &str) -> (i32, String) {
    legs::check(T, stem, &format!("{}\n", src.replace("{N}", number)))
}

#[test]
fn a_number_that_the_float_does_not_hold_has_a_warning() {
    for (stem, src) in PLACES {
        let (rc, out) = check(stem, src, "9007199254740993");
        assert_eq!(rc, 0, "{stem}: {out}");
        let words = "is 9007199254740993, which `f64` does not hold: its value is 9007199254740992";
        assert_eq!(out.matches(words).count(), 1, "{stem}: {out}");
        for number in ["9007199254740992", "-3", "16777217"] {
            let (rc, out) = check(&format!("{stem}_held"), src, number);
            assert!(rc == 0 && !out.contains("does not hold"), "{stem}: {out}");
        }
    }
    let src = "fn main() -> i64 { let z: f32 = {N}; return 0; }";
    let (_, out) = check("single", src, "16777217");
    let words = "is 16777217, which `f32` does not hold: its value is 16777216";
    assert!(out.contains(words), "{out}");
    let (_, out) = check("whole", src, "16777216");
    assert!(!out.contains("does not hold"), "{out}");
}

#[test]
fn a_truth_value_is_no_float() {
    for (stem, src) in PLACES {
        for word in ["true", "false"] {
            let (rc, out) = check(&format!("{stem}_{word}"), src, word);
            assert!(rc != 0 && out.contains("E20"), "{stem}: {word}: {out}");
        }
    }
}
