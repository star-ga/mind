// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The left operand alone gives a shift its type and its sign: a `u64` count makes no signed value
//! unsigned, whatever form the two operands have (docs/errors.md). In the MLIR executable and in
//! `mindc test`.
//!
//! Each program gives 1, or the number of its first wrong row. A value comes from a parameter or a
//! call, so that no constant folds it.
//!
//! Mutants of `Typer::bitwise` (src/eval/int_types/ops.rs):
//! - `count = false`: `a_u64_count_from_a_part_or_a_block` is red;
//! - `own` replaced by `l` in `signed`: `a_u64_count_beside_joined_bits` is red;
//! - `signed = true`: `an_unsigned_value_stays_unsigned` is red;
//! - the cast of the count as an arm of the `match` on the left operand:
//!   `a_u64_count_beside_a_narrow_form` is red.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test shift_count_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{Modules, assert_both};

/// `(items, body of fn(k: TYPE), TYPE, argument, right)`.
type Row = (&'static str, &'static str, &'static str, &'static str, i64);

fn run(stem: &str, import: &str, modules: Modules, rows: &[Row]) {
    let mut main = String::from(import);
    let mut calls = String::new();
    for (i, (items, body, ty, arg, right)) in rows.iter().enumerate() {
        let n = i + 2;
        main += &format!("{items}\nfn c{n}(k: {ty}) -> i64 {{ {body} }}\n");
        calls += &format!("    if c{n}({arg}) != 0 - {} {{ return {n}; }}\n", -right);
    }
    main += &format!("fn score() -> i64 {{\n{calls}    return 1;\n}}\n");
    assert_both(stem, &main, modules, 1);
}

/// The type of the count is lost in a part of a tuple, a value of a block and a field.
#[test]
fn a_u64_count_from_a_part_or_a_block() {
    run(
        "shift_count_part",
        "",
        &[],
        &[
            (
                "",
                "let t: (u64, i64) = (5, 1); let (s, w) = t; return (k << s) as i64;",
                "i8",
                "127",
                -32,
            ),
            (
                "",
                "let t: (u64, i64) = (70000, 1); return (k >> t.0) as i64;",
                "i16",
                "0 - 32768",
                -32768,
            ),
            (
                "",
                "return (k << { let t: u64 = 70000; t }) as i64;",
                "i16",
                "0 - 32768",
                -32768,
            ),
            (
                "struct S { n: u64 }\nfn mk(n: u64) -> S { return S { n: n }; }",
                "return k >> mk(1).n;",
                "i64",
                "0 - 8",
                -4,
            ),
            (
                "",
                "let t: (u64, i64) = (1, 1); return (k >> t.0) as i64;",
                "i32",
                "0 - 8",
                -4,
            ),
            (
                "",
                "let t: (u64, i64) = (5, 1); return ((k << t.0) / 3) as i64;",
                "i8",
                "0 - 3",
                -32,
            ),
            (
                "",
                "let t: (u64, i64) = (5, 1); if (k >> t.0) < 0 { return 0 - 1; } return 0;",
                "i8",
                "0 - 3",
                -1,
            ),
        ],
    );
}

/// The type of the value is written beside it, and the count is still a signed one.
#[test]
fn a_u64_count_beside_a_narrow_form() {
    let top = "9223372036854775807";
    run(
        "shift_count_form",
        "import lib_a;\n",
        &[("lib_a", "pub const A: i8 = -3;\npub const B: i16 = -3;\n")],
        &[
            (
                "const D: i8 = -3;",
                "return (D << k) as i64;",
                "u64",
                "5",
                -96,
            ),
            ("", "return (D >> k) as i64;", "u64", "5", -1),
            (
                "const F: i8 = -128;",
                "return (F >> k) as i64;",
                "u64",
                top,
                -1,
            ),
            (
                "const G: i16 = -3;",
                "return (G << k) as i64;",
                "u64",
                "5",
                -96,
            ),
            ("", "return (lib_a.A >> k) as i64;", "u64", "5", -1),
            ("", "return (lib_a.B >> k) as i64;", "u64", "5", -1),
            (
                "",
                "return ({ let s: i8 = -128; s } >> k) as i64;",
                "u64",
                top,
                -1,
            ),
            (
                "",
                "let a: [i8; 2] = [-3, 1]; return (a[0] << k) as i64;",
                "u64",
                "5",
                -96,
            ),
            (
                "const C: [i16; 2] = [-32768, 1];",
                "return (C[0] >> k) as i64;",
                "u64",
                top,
                -1,
            ),
            (
                "fn some() -> Option<i8> { return Some(-128); }",
                "return (some().unwrap() >> k) as i64;",
                "u64",
                top,
                -1,
            ),
        ],
    );
}

/// `a | b` asks for no width in arithmetic, but it has the sign of its parts.
#[test]
fn a_u64_count_beside_joined_bits() {
    run(
        "shift_count_bits",
        "",
        &[],
        &[
            (
                "",
                "let a: i8 = -3; let b: i8 = 0; return ((a | b) >> k) as i64;",
                "u64",
                "5",
                -1,
            ),
            (
                "",
                "let a: i16 = -96; let b: i16 = 0; return ((a ^ b) >> k) as i64;",
                "u64",
                "5",
                -3,
            ),
            (
                "",
                "let a: i8 = -96; return ((a & (a | 1)) >> k) as i64;",
                "u64",
                "5",
                -3,
            ),
        ],
    );
}

/// The twins: a `u64` value keeps its sign bit as a number, and a `u8` stays positive.
#[test]
fn an_unsigned_value_stays_unsigned() {
    let main = "fn a(x: u64, k: u64) -> i64 { return (x >> k) as i64; }\n\
        fn b(x: u8, k: u64) -> i64 { return (x >> k) as i64; }\n\
        fn c(x: u8, y: u8, k: u64) -> i64 { return ((x | y) >> k) as i64; }\n\
        fn d(k: u64) -> i64 { let x: u64 = 12000000000000000000 >> k; return x as i64; }\n\
        fn e(x: u64, y: u8, k: u64) -> i64 { return ((x | y) >> k) as i64; }\n\
        fn score() -> i64 {\n    \
        if a(9223372036854775808, 62) != 2 { return 2; }\n    \
        if b(200, 1) != 100 { return 3; }\n    \
        if c(200, 0, 1) != 100 { return 4; }\n    \
        if d(1) != 6000000000000000000 { return 5; }\n    \
        if e(9223372036854775808, 1, 62) != 2 { return 6; }\n    \
        return 1;\n}\n";
    assert_both("shift_count_unsigned", main, &[], 1);
}
