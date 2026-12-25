// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `for` variable with the name of a module constant, in the native build. The native compiler
//! gives the loop variable a name of its own, so the constant read after the loop, or in its
//! range, keeps its value. Each program has the value that the MLIR build gives.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test native_for_over_const`

#![cfg(all(feature = "cross-module-imports", feature = "std-surface"))]

mod native_bridge_support;
use native_bridge_support::{Project, assert_native_result};

fn program(body: &str) -> String {
    format!(
        "const N: i64 = 5;\nconst M: i64 = 9;\nfn main() -> i64 {{\n    let mut s: i64 = 0;\n    \
         {body}\n}}\n"
    )
}

#[test]
fn a_loop_whose_name_is_not_read_again_builds() {
    for (name, body, want) in [
        ("unread", "for N in 0..3 { s = s + N; } return s;", 3),
        (
            "two_loops",
            "for N in 0..3 { s = s + N; } for N in 0..4 { s = s + N; } return s;",
            9,
        ),
        (
            "let_after",
            "for N in 0..3 { s = s + N; } let N: i64 = 2; return s * 10 + N;",
            32,
        ),
        (
            "in_a_loop",
            "let mut k: i64 = 0; while k < 2 { for N in 0..3 { s = s + N; } k = k + 1; } return s;",
            6,
        ),
        (
            "nested",
            "for N in 0..2 { for M in 0..2 { s = s + N + M; } } return s;",
            4,
        ),
    ] {
        let p = Project::new(name);
        p.write("src/main.mind", &program(body));
        let (code, stderr, bytes) = p.build_native("src/main.mind");
        assert_eq!(code, 0, "{name}:\n{stderr}");
        assert_native_result(&p, &bytes.expect("artifact"), want, name);
    }
}

#[test]
fn a_name_that_is_read_as_the_constant_has_its_value() {
    for (name, body, want) in [
        (
            "after",
            "for N in 0..3 { s = s + N; } return s * 10 + N;",
            35,
        ),
        ("end_of_range", "for N in 0..N { s = s + N; } return s;", 10),
        (
            "start_of_range",
            "for N in N..7 { s = s + N; } return s;",
            11,
        ),
        (
            "next_turn",
            "let mut k: i64 = 0; while k < 2 { s = s + N; for N in 0..3 { s = s + N; } \
             k = k + 1; } return s;",
            16,
        ),
        (
            "after_a_branch",
            "if s == 0 { for N in 0..3 { s = s + N; } } return s * 10 + N;",
            35,
        ),
    ] {
        let p = Project::new(name);
        p.write("src/main.mind", &program(body));
        let (code, stderr, bytes) = p.build_native("src/main.mind");
        assert_eq!(code, 0, "{name}:\n{stderr}");
        assert_native_result(&p, &bytes.expect("artifact"), want, name);
    }
}
