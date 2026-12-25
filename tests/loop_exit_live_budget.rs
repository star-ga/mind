// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each `break` / `continue` records the bindings in scope at that point, so
//! the recorded total grows with (bindings x loop exits). Lowering keeps that
//! total under a fixed compile budget and refuses a larger program with a
//! coded refusal, instead of growing compile memory without a limit.

// Loop exit snapshots exist on the std-surface lowering only (break and continue).
#![cfg(feature = "std-surface")]

/// `fn main` with `n` bindings, then `n` loops that each hold one `break`.
fn source(n: usize) -> String {
    let mut src = String::from("fn main() -> i64 {\n");
    for i in 0..n {
        src.push_str(&format!("    let a{i} = 1;\n"));
    }
    for _ in 0..n {
        src.push_str("    while 1 == 2 {\n        break;\n    }\n");
    }
    src.push_str("    return 0;\n}\n");
    src
}

fn lower(n: usize) -> Result<libmind::ir::IRModule, String> {
    let module = libmind::parser::parse(&source(n)).expect("the source parses");
    libmind::eval::lower_to_ir(&module).map_err(|refusal| refusal.to_string())
}

#[test]
fn loop_exit_snapshots_over_the_budget_are_refused() {
    let refusal = lower(1_100).expect_err("1,100 bindings x 1,100 exits must be refused");
    assert!(refusal.contains("loop-exit"), "{refusal}");
}

#[test]
fn loop_exit_snapshots_under_the_budget_lower() {
    lower(100).expect("100 bindings x 100 exits stay under the budget");
}
