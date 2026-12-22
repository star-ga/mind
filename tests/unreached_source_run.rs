// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A source file beside the entry that no import reaches does not change the program.
//!
//! Before, `lib_a.v()` was refused (E2003) when an unimported `lib_b` exported a `v` of another
//! type, a constant was unknown (E2002), and equal signatures failed in the linker.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test unreached_source_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build};

#[test]
fn an_unimported_module_with_the_same_name_is_not_part_of_the_program() {
    let function = "pub fn v() -> i64 { return 3; }";
    let constant = "pub const v: i64 = 3;\npub fn z() -> i64 { return 0; }";
    for (name, call, lib_a, lib_b) in [
        (
            "other_type",
            "lib_a.v()",
            function,
            "pub fn v() -> string { return \"x\"; }",
        ),
        (
            "same_type",
            "lib_a.v()",
            function,
            "pub fn v() -> i64 { return 4; }",
        ),
        ("bare", "v()", function, "pub fn v() -> i64 { return 4; }"),
        ("constant", "lib_a.v", constant, "pub const v: i64 = 4;"),
    ] {
        let main = format!("import lib_a;\nfn score() -> i64 {{ return {call}; }}");
        assert_both(name, &main, &[("lib_a", lib_a), ("lib_b", lib_b)], 3);
    }
}

/// An import through another module reaches its target, so both keep their part.
#[test]
fn a_module_that_an_import_reaches_stays_in() {
    let lib_a = "import lib_c;\npub fn v() -> i64 { return lib_c.w() + 1; }";
    let lib_c = "pub fn w() -> i64 { return 6; }";
    let main = "import lib_a;\nfn score() -> i64 { return lib_a.v(); }";
    let modules = [
        ("lib_a", lib_a),
        ("lib_b", "pub fn w() -> i64 { return 9; }"),
        ("lib_c", lib_c),
    ];
    assert_both("transitive", main, &modules, 7);
}

/// A file that no import reaches and that another file uses keeps its part, though it shares a
/// name. (`mindc test` reads imported files only.)
#[test]
fn an_unimported_module_that_is_used_stays_in() {
    let main = "import lib_a;\nfn score() -> i64 { return lib_a.v() + helper(); }";
    let modules = [
        (
            "lib_a",
            "pub const K: i64 = 3;\npub fn v() -> i64 { return K + 2; }",
        ),
        (
            "lib_b",
            "const K: i64 = 7;\npub fn helper() -> i64 { return 7; }",
        ),
    ];
    assert_build("used", main, &modules, 12);
}
