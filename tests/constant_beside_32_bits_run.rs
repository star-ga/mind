// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant of 64 bits beside a 32-bit value keeps its bits in a build, as in `mindc test`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test constant_beside_32_bits_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both};

/// `n()` is 3000000 and `f` gives 3000000000000. A comparison of the two in one line would cut
/// both sides alike, so the result leaves a function and is divided.
fn row(name: &str, decls: &str, body: &str, modules: Modules) {
    let main = format!(
        "{decls}\nfn n() -> i32 {{ 3000000 }}\nfn f() -> i64 {{ {body} }}\n\
         fn score() -> i64 {{ if f() / 1000000 == 3000000 {{ 1 }} else {{ 2 }} }}\n"
    );
    assert_both(&format!("half_{name}"), &main, modules, 1);
}

#[test]
fn a_name_of_a_constant_keeps_its_64_bits() {
    let k = "let k: i64 = 1000000;";
    let rows = [
        ("let", "", format!("{k} return n() * k;")),
        ("left", "", format!("{k} return k * n();")),
        (
            "untyped",
            "",
            "let k = 1000000; return n() * k;".to_string(),
        ),
        ("copy", "", format!("{k} let j = k; return n() * j;")),
        (
            "item",
            "const K: i64 = 1000000;",
            "return n() * K;".to_string(),
        ),
        (
            "item_name",
            "const K: i64 = 1000000;",
            "let k = K; return n() * k;".to_string(),
        ),
        (
            "negative",
            "",
            "let k: i64 = -1000000; return 0 - n() * k;".to_string(),
        ),
        (
            "assigned",
            "",
            "let mut k: i64 = f2(); k = 1000000; return n() * k;".to_string(),
        ),
        (
            "compound",
            "",
            "let mut r: i64 = 1000000; r *= n(); return r;".to_string(),
        ),
        (
            "sum",
            "",
            "let k: i64 = 2999997000000; return n() + k;".to_string(),
        ),
        (
            "difference",
            "",
            "let k: i64 = 3000003000000; return k - n();".to_string(),
        ),
        (
            "bits",
            "",
            "let k: i64 = 4294967296; return (n() | k) - 4294967296 + 2999997000000;".to_string(),
        ),
    ];
    for (name, decls, body) in rows {
        row(
            name,
            &format!("{decls}\nfn f2() -> i64 {{ 7 }}"),
            &body,
            &[],
        );
    }
}

#[test]
fn a_parameter_and_a_module_constant_do_too() {
    let k = "let k: i64 = 1000000;";
    for ty in ["i32", "u32"] {
        let decls = format!("fn g(p: {ty}) -> i64 {{ {k} return p * k; }}");
        row(
            &format!("parameter_{ty}"),
            &decls,
            "return g(3000000);",
            &[],
        );
        let wide = format!("fn g(p: {ty}) -> i64 {{ return p + 2999997000000; }}");
        row(&format!("number_{ty}"), &wide, "return g(3000000);", &[]);
    }
    let nums = [("nums", "pub const K: i64 = 1000000;\n")];
    row("module", "import nums;", "return n() * nums.K;", &nums);
}

/// A constant above the range of the `i32` beside it is compared as a whole. The bare literal is
/// `E2408` there (`literal_range_run`).
#[test]
fn a_comparison_and_a_division_read_the_whole_constant() {
    let answer = "return 3000000000000;";
    let rows = [
        (
            "less",
            format!("let k: i64 = 4294967297; if n() < k {{ {answer} }} return 0;"),
        ),
        (
            "equal",
            format!("let k: i64 = 4297967296; if n() == k {{ return 0; }} {answer}"),
        ),
        (
            "divide",
            "let k: i64 = 4294967298; return 3000000000000 + n() / k;".to_string(),
        ),
        (
            "modulo",
            "let k: i64 = 4294967298; return 2999997000000 + n() % k;".to_string(),
        ),
    ];
    for (name, body) in rows {
        row(name, "", &body, &[]);
    }
    let less = "const BIG = 3000000000;\nfn g(p: i32) -> i64 { if p < BIG { return 3000000000000; } return 0; }";
    row("less_constant", less, "return g(5);", &[]);
}

/// A number that is written beside the value has its type: the result wraps at 32 bits.
#[test]
fn a_written_number_stays_one_of_32_bits() {
    let main = "fn n() -> i32 { 2147483647 }\nfn f() -> i64 { return n() + 1; }\n\
                fn score() -> i64 { if f() < 0 { 1 } else { 2 } }\n";
    assert_both("half_written", main, &[], 1);
    let loops = "fn g(p: i32) -> i64 { let mut s: i64 = 0; let mut i: i64 = 0;\n\
                 while i < p { s = s + p * i; i = i + 1; } return s; }\n\
                 fn score() -> i64 { g(4) }\n";
    assert_both("half_counter", loops, &[], 24);
}
