// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Stored values of another layout that are accepted with a warning and give a wrong value, or two
//! values. Each row here is a known limit: the right answer is a refusal.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, check, eval_passes};

const DECLS: &str = "struct A { x: i64 }\nstruct B { y: f64, x: i64 }\nstruct H { a: A }\n";

/// Known limit: 0 for 4; the read stands behind a second name or in a field of the record.
/// Refused: `return a.x`.
const LOST_READS: &[(&str, &str)] = &[
    (
        "field_of_a_literal",
        r#"fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; return h.a.x; }"#,
    ),
    (
        "assigned_field",
        r#"fn score() -> i64 { let mut h: H = H { a: A { x: 1 } }; h.a = B { y: 7.5, x: 4 }; return h.a.x; }"#,
    ),
    (
        "second_name",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let got: i64 = a.x; return got; }"#,
    ),
    (
        "second_name_of_an_argument",
        r#"fn f(a: A) -> i64 { let got: i64 = a.x; return got; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "second_name_of_a_result",
        r#"fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return got; }"#,
    ),
];

/// A warning and no error, `built` from the program and `tested` from `mindc test`.
fn assert_two(stem: &str, program: &str, built: i64, tested: i64) {
    let (status, log) = check(&format!("{stem}_check"), program, &[]);
    assert_eq!(status, 0, "{stem}:\n{log}");
    assert!(log.contains("and this is"), "{stem}:\n{log}");
    assert_build(stem, program, &[], built);
    let (ok, log) = eval_passes(stem, program, &[], tested);
    assert!(ok, "{stem}: mindc test gives {tested}:\n{log}");
}

#[test]
fn a_read_behind_a_second_name_or_in_a_field_is_not_refused() {
    for (name, program) in LOST_READS {
        let program = format!("{DECLS}{program}");
        assert_two(&format!("limit_lost_{name}"), &program, 0, 4);
    }
}
