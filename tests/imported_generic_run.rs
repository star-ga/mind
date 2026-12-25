// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call of a generic function of another module.
//!
//! Before: the build ended in the linker with an undefined symbol, or in a type error of the
//! lowered text, while `mindc test` gave the value. The declaring module now emits the instances
//! that its readers ask for (an `i64`, `f64` or `bool` argument); any other call is refused by
//! name, at its place.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test imported_generic_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused, eval_passes};

const ID: &str = "pub fn id<T>(x: T) -> T {\n    return x;\n}\n";
const GENERIC: &[(&str, &str)] = &[("lib_a", ID)];

fn refused(stem: &str, main: &str, modules: &[(&str, &str)], expected: i64, line: u32) {
    let (ok, log) = eval_passes(stem, main, modules, expected);
    assert!(ok, "{stem}: mindc test must give {expected}:\n{log}");
    let at = format!("main.mind:{line}:");
    let needles = [
        "lower::imported_generic",
        "the generic function `",
        at.as_str(),
    ];
    assert_refused(stem, main, modules, &needles);
}

#[test]
fn a_number_a_float_and_a_bool_give_their_values() {
    assert_both(
        "generic_values",
        "import lib_a;\nfn score() -> i64 {\n    let yes: bool = true;\n    \
         let a: i64 = lib_a.id(5);\n    let f: f64 = lib_a.id(2.5);\n    \
         let b: bool = id(yes);\n    let t: i64 = if f > 2.0 { 10 } else { 0 };\n    \
         let u: i64 = if b { 100 } else { 0 };\n    a + t + u\n}\n",
        GENERIC,
        115,
    );
}

#[test]
fn two_readers_share_one_instance() {
    assert_both(
        "generic_two_readers",
        "import lib_a;\nimport lib_b;\nfn score() -> i64 {\n    \
         lib_b.twice(4) + lib_a.id(1)\n}\n",
        &[
            ("lib_a", ID),
            (
                "lib_b",
                "import lib_a;\npub fn twice(x: i64) -> i64 {\n    \
                 return lib_a.id(x) + lib_a.id(x);\n}\n",
            ),
        ],
        9,
    );
}

#[test]
fn the_body_reads_the_private_names_of_its_own_module() {
    assert_both(
        "generic_private",
        "import lib_a;\nconst K: i64 = 100;\nfn helper(x: i64) -> i64 {\n    \
         return x * 1000;\n}\nfn score() -> i64 {\n    \
         lib_a.keep(5) + helper(0) + K - 100\n}\n",
        &[(
            "lib_a",
            "const K: i64 = 7;\nfn helper(x: i64) -> i64 {\n    return x + K;\n}\n\
             pub fn keep<T>(x: T) -> T {\n    if helper(K) == 14 {\n        return x;\n    }\n    \
             return x + x;\n}\n",
        )],
        5,
    );
}

#[test]
fn a_call_that_is_never_run_is_not_refused() {
    assert_both(
        "generic_never_run",
        "import lib_a;\nfn score() -> i64 {\n    if false {\n        \
         let s: String = lib_a.id(\"ab\");\n        return lib_a.id(5) + s.len();\n    }\n    \
         7\n}\n",
        GENERIC,
        7,
    );
}

#[test]
fn a_string_argument_is_refused_by_name() {
    refused(
        "generic_string",
        "import lib_a;\nfn score() -> i64 {\n    let s: String = lib_a.id(\"ab\");\n    \
         s.len()\n}\n",
        GENERIC,
        2,
        3,
    );
}

#[test]
fn a_record_of_the_declaring_module_is_refused_by_name() {
    refused(
        "generic_record",
        "import lib_a;\nfn score() -> i64 {\n    let p: P = lib_a.id(P { a: 4 });\n    p.a\n}\n",
        &[(
            "lib_a",
            "pub struct P {\n    a: i64,\n}\npub fn id<T>(x: T) -> T {\n    return x;\n}\n",
        )],
        4,
        3,
    );
}

#[test]
fn a_template_that_calls_a_generic_function_is_refused_by_name() {
    refused(
        "generic_nested",
        "import lib_a;\nfn score() -> i64 {\n    lib_a.outer(5)\n}\n",
        &[(
            "lib_a",
            "fn inner<T>(x: T) -> T {\n    return x;\n}\n\
             pub fn outer<T>(x: T) -> T {\n    return inner(x);\n}\n",
        )],
        5,
        3,
    );
}

#[test]
fn a_generic_function_of_the_calling_module_stays_right_beside_the_import() {
    assert_both(
        "generic_own",
        "import lib_a;\nfn id<T>(x: T) -> T {\n    return x;\n}\nfn score() -> i64 {\n    \
         id(5) + lib_a.one()\n}\n",
        &[(
            "lib_a",
            "pub fn other<T>(x: T) -> T {\n    return x;\n}\npub fn one() -> i64 {\n    return 1;\n}\n",
        )],
        6,
    );
}
