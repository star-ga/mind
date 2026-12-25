// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A built `Option` or tuple compares beside a null of its own type, also across modules.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test operand_kinds_built_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

/// `lib.make()` is not the own `make`, and a module that is imported keeps its built values.
#[test]
fn a_built_value_is_known_across_modules() {
    let main = "import maker;\nfn make() -> Option<i64> { return Some(1); }\n\
        fn score() -> i64 { if maker.make() == None { return 4; } return 3; }";
    let maker = "pub fn make() -> Option<i64> { return 0; }";
    // The build reads the other module.
    assert_refused("qualified_make", main, &[("maker", maker)], &["E2005"]);
    let maker = "fn find(k: i64) -> Option<i64> { if k > 0 { return Some(k); } return None; }\n\
        pub fn ask() -> i64 { let n: Option<i64> = 0; if find(3) == None { return 4; } return 3; }";
    let main = "import maker;\nfn score() -> i64 { return maker.ask(); }";
    assert_both("imported_built", main, &[("maker", maker)], 3);
}

/// A `Result` and a tuple compare beside a null of their own type, as an `Option` does.
#[test]
fn a_built_tuple_compares_beside_a_null_one() {
    let main = "fn pair() -> (i64, i64) { return (1, 2); }\n\
        fn score() -> i64 { let t: (i64, i64) = 0; if pair() != (1, 2) { return 4; } return 3; }";
    assert_both("tuple_beside_null", main, &[], 3);
}
