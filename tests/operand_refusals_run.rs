// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operand that has no meaning for its operator or its declared type is refused with a code and
//! a position, and the nearest right program keeps its value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test operand_refusals_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, eval_passes};
use libmind::pipeline::{CompileError, CompileOptions, compile_source_with_name};

/// Each program is refused with `code`, at a position, by the checker and by `mindc test`.
fn refused(stem: &str, programs: &[&str], code: &str) {
    for (at, program) in programs.iter().enumerate() {
        match compile_source_with_name(program, None, &CompileOptions::default()) {
            Err(CompileError::TypeError(errors)) => {
                assert_eq!(errors[0].code, code, "{program}: {}", errors[0].message);
                assert!(errors[0].span.is_some(), "{program}: a position");
            }
            other => panic!("{program}: not refused: {:?}", other.is_ok()),
        }
        let (passed, log) = eval_passes(&format!("{stem}{at}"), program, &[], 0);
        assert!(!passed, "{stem}{at}: mindc test must refuse:\n{log}");
    }
}

// Catches the removal of `no_float` from a bit or truth arm of the class walk.
#[test]
fn a_float_is_no_bit_and_no_truth_operand() {
    refused(
        "float_bits",
        &[
            "fn score() -> i64 { let a: f64 = 6.0; let b: f64 = 3.0; let c = a | b; return c as i64; }",
            "fn score() -> i64 { let a: f64 = 6.0; let c = ~a; return c as i64; }",
        ],
        "E2013",
    );
    refused(
        "float_truth",
        &[
            "fn score() -> i64 { let a: f64 = 2.0; let b: f64 = 3.0; if a && b { return 11; } return 22; }",
            "fn score() -> i64 { let a: f64 = 2.0; if !a { return 11; } return 22; }",
        ],
        "E2013",
    );
    let right = "fn score() -> i64 { let a: f64 = 6.0; let k: i64 = 3;\n \
                 if a != 0.0 && !(a < 1.0) { return ((a as i64) | 1) + (k & 1); }\n return 22; }";
    assert_both("float_bits_right", right, &[], 8);
}

// Catches `operand_class` falling back to the class that only knows float fields.
#[test]
fn an_integer_field_mixed_with_a_float_is_refused() {
    refused(
        "int_field",
        &[
            "struct P { n: i64 }\nfn score() -> i64 { let p: P = P { n: 3 }; let r: f64 = p.n * 1.5; if r == 4.5 { return 1; } return 2; }",
        ],
        "E2013",
    );
    let right = "struct P { n: i64, w: f64 }\nfn score() -> i64 { let p: P = P { n: 3, w: 1.5 }; \
                 let r: f64 = (p.n as f64) * p.w; if r == 4.5 && p.n * 2 == 6 { return 1; } return 2; }";
    assert_both("int_field_right", right, &[], 1);
}

// Catches the loss of `number_binding`, or a number fact that survives a rebind.
#[test]
fn an_index_into_a_number_is_refused() {
    refused(
        "index_number",
        &["fn score() -> i64 { let n: i64 = 7; let k: i64 = 3; return n[k]; }"],
        "E2001",
    );
    let right =
        "fn score() -> i64 { let n: i64 = 7; let s: i64 = n; let n = [4, 5]; return n[1] + s; }";
    assert_both("index_shadow_right", right, &[], 12);
}

// Catches the removal of the tensor call in the literal check, or of either of its two rules.
#[test]
fn a_tensor_literal_that_does_not_fit_its_type_is_refused() {
    refused(
        "tensor_literal",
        &["fn score() -> i64 { let t: tensor<i64[3]> = [5, 9]; return t[1]; }"],
        "E2001",
    );
    let right = "fn score() -> i64 { let t: tensor<i32[2]> = [2, -2147483648]; \
                 let w: tensor<i64[2]> = [2, 4294967299]; if t[1] < 0 && w[1] > 3 { return 1; } return 2; }";
    assert_both("tensor_literal_right", right, &[], 1);
    // A number above the largest `i32` keeps its low bits, as in each other place of the type.
    let cut = "fn score() -> i64 { let t: tensor<i32[2]> = [2, 4294967299]; \
               if t[1] == 3 { return 1; } return 2; }";
    assert_both("tensor_literal_cut", cut, &[], 1);
}
