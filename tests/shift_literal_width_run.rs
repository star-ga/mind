// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A shift of integer literals has the type of its place, and its count is taken modulo that
//! width: `let m: u8 = 1 << c` is 2 for a `c` of 9 (docs/errors.md). In the MLIR executable and in
//! `mindc test`.
//!
//! Each program gives 1, or the number of its first wrong row. A count comes from a parameter or a
//! call, so that no constant folds it. The right values of the table come from [`right`], the
//! others are written by hand.
//!
//! Mutants (src/eval/int_types):
//! - `settle` gives `None`: the first three tests are red;
//! - `settle_beside` returns at once: `a_literal_beside_an_operand` is red;
//! - `shifted` does not ask `settle_beside`: `a_literal_beside_an_operand` is red;
//! - `ask` returns at once: `a_literal_beside_an_operand` is red;
//! - `hide` adds no name: `a_literal_without_a_narrow_place` is red;
//! - `parts` gives no part: `each_place_gives_its_type` is red;
//! - `settle_joined` returns at once: `a_literal_beside_an_operand` is red;
//! - `reads_sign` gives `false`: `a_literal_beside_an_operand` is red.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test shift_literal_width_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::assert_both;

/// `(body of fn(c: i64), argument, right)`.
type Row = (&'static str, i64, i64);

/// The program that calls each function and gives 1, or the number of the first wrong row.
fn program(items: &str, rows: &[(String, String, i64)]) -> String {
    let mut main = String::from(items);
    let mut calls = String::new();
    for (i, (function, argument, right)) in rows.iter().enumerate() {
        let n = i + 2;
        main += &function.replace("NAME", &format!("c{n}"));
        let right = match right {
            &i64::MIN => "(0 - 9223372036854775807 - 1)".to_string(),
            n if *n < 0 => format!("(0 - {})", -n),
            n => n.to_string(),
        };
        calls += &format!("    if c{n}({argument}) != {right} {{ return {n}; }}\n");
    }
    main + &format!("fn score() -> i64 {{\n{calls}    return 1;\n}}\n")
}

fn run(stem: &str, items: &str, rows: &[Row]) {
    let row = |(body, count, right): &Row| {
        let function = format!("fn NAME(c: i64) -> i64 {{ {body} }}\n");
        (function, format!("0 + {count}"), *right)
    };
    let rows: Vec<_> = rows.iter().map(row).collect();
    assert_both(stem, &program(items, &rows), &[], 1);
}

/// `value` shifted at `bits`, by the rule: the count modulo the width, then a cut to the width.
fn right(bits: u32, signed: bool, value: i64, op: &str, count: i64) -> i64 {
    let count = count.rem_euclid(i64::from(bits)) as u32;
    let moved = match op {
        "<<" => i128::from(value) << count,
        _ => i128::from(value) >> count,
    };
    let low = moved.rem_euclid(1i128 << bits);
    let high = signed && low >> (bits - 1) == 1;
    (if high { low - (1i128 << bits) } else { low }) as i64
}

/// Each type, each direction, each count at an edge, and a count of a narrower and a wider type.
#[test]
fn a_count_is_taken_modulo_the_width_of_the_place() {
    assert_eq!(right(8, false, 1, "<<", 9), 2);
    assert_eq!(right(8, true, 1, "<<", 7), -128);
    assert_eq!(right(32, true, -100, ">>", 33), -50);
    let types = [
        ("u8", 8, false),
        ("i8", 8, true),
        ("u16", 16, false),
        ("i16", 16, true),
        ("u32", 32, false),
        ("i32", 32, true),
        ("u64", 64, false),
        ("i64", 64, true),
        ("usize", 64, false),
    ];
    for (ty, bits, signed) in types {
        let mut rows = Vec::new();
        for op in ["<<", ">>"] {
            let value = match op {
                "<<" => 1,
                _ if signed => -100,
                _ => 100,
            };
            let width = i64::from(bits);
            for count in [0, width - 1, width, width + 1, 2 * width + 1, 64, 65, -1] {
                for of in ["i64", "u8", "i32", "u64"] {
                    if count < 0 && of.starts_with('u') {
                        continue;
                    }
                    let function = format!(
                        "fn NAME(c: {of}) -> i64 {{ let m: {ty} = {value} {op} c; return m as i64; }}\n"
                    );
                    let argument = match count {
                        -1 => "0 - 1".to_string(),
                        n => n.to_string(),
                    };
                    rows.push((function, argument, right(bits, signed, value, op, count)));
                }
            }
        }
        assert_eq!(rows.len(), 60);
        assert_both(&format!("shift_width_{ty}"), &program("", &rows), &[], 1);
    }
}

#[test]
fn each_place_gives_its_type() {
    run(
        "shift_width_place",
        "struct S { a: u8, b: i64 }\n\
         enum E { V(u8), N }\n\
         const K: u8 = 1 << 9;\n\
         const L: u32 = 1 << 33;\n\
         const A: [u8; 2] = [1 << 9, 3];\n\
         fn take(v: u8) -> i64 { return v as i64; }\n\
         fn ret(c: i64) -> u8 { return 1 << c; }\n\
         fn tail(c: i64) -> u16 { 1 << c }\n",
        &[
            ("return ret(c) as i64;", 9, 2),
            ("return tail(c) as i64;", 17, 2),
            ("return take(1 << c);", 9, 2),
            ("return K as i64 + c;", 0, 2),
            ("return L as i64 + c;", 0, 2),
            ("return A[c] as i64;", 0, 2),
            ("let mut m: u8 = 0; m = 1 << c; return m as i64;", 9, 2),
            ("let mut m: u8 = 1 << c; m <<= c; return m as i64;", 9, 4),
            ("let mut m: u8 = 200 >> c; m >>= c; return m as i64;", 9, 50),
            (
                "let s = S { a: 1 << c, b: 1 << c }; return s.a as i64 + s.b;",
                9,
                514,
            ),
            (
                "let mut s = S { a: 0, b: 0 }; s.a = 1 << c; return s.a as i64;",
                9,
                2,
            ),
            ("let xs: [u8; 2] = [1 << c, 0]; return xs[0] as i64;", 9, 2),
            (
                "let mut xs: [u8; 2] = [0, 0]; xs[1] = 1 << c; return xs[1] as i64;",
                9,
                2,
            ),
            (
                "let t: (u8, i64) = (1 << c, 1 << c); return t.0 as i64 + t.1;",
                9,
                514,
            ),
            (
                "let o: Option<u8> = Some(1 << c); return match o { Some(v) => v as i64, None => 0 };",
                9,
                2,
            ),
            (
                "let e = E::V(1 << c); return match e { E::V(v) => v as i64, E::N => 0 };",
                9,
                2,
            ),
            (
                "let m: u8 = if c > 2 { 1 << c } else { 0 }; return m as i64;",
                9,
                2,
            ),
            (
                "let m: u16 = match c { 17 => 1 << c, _ => 0 }; return m as i64;",
                17,
                2,
            ),
        ],
    );
}

#[test]
fn a_literal_beside_an_operand() {
    run(
        "shift_width_operand",
        "const U = 1;\n\
         fn two() -> u8 { return 2; }\n\
         fn nine() -> i64 { return 9; }\n\
         fn half(d: i32, c: i64) -> u64 { return (1 << d) >> c; }\n",
        &[
            ("let x: u8 = 2; return (x + (1 << c)) as i64;", 9, 4),
            ("let x: u32 = 2; return ((1 << c) + x) as i64;", 33, 4),
            ("let x: u8 = 2; return (x | (1 << c)) as i64;", 10, 6),
            (
                "let x: u8 = 2; if x == (1 << c) { return 1; } return 0;",
                9,
                1,
            ),
            (
                "let x: u32 = 3; if (1 << c) < x { return 1; } return 0;",
                33,
                1,
            ),
            // The operands of a bit operator that is moved itself.
            ("let x: u8 = 0; return ((x | (1 << c)) >> 1) as i64;", 9, 1),
            (
                "let x: u32 = 0; return (((1 << c) ^ x) >> 1) as i64;",
                33,
                1,
            ),
            (
                "let x: i32 = 7; return ((x & (1 << c)) << 1) as i64;",
                33,
                4,
            ),
            (
                "let x: u8 = 0; return (((x | (1 << c)) ^ 1) >> 1) as i64;",
                9,
                1,
            ),
            (
                "let x: i8 = 0; return ((x | (1 << c)) >> 1) as i64;",
                7,
                -64,
            ),
            ("let m: u8 = (1 << c) + 1; return m as i64;", 9, 3),
            ("let m: u8 = 1 - (1 << c); return m as i64;", 9, 255),
            (
                "let m: u32 = 1 - (1 << c); return m as i64;",
                33,
                4294967295,
            ),
            ("let m: u8 = (1 << c) * 3 / 4; return m as i64;", 9, 1),
            ("let m: u8 = (1 + 1) << c; return m as i64;", 9, 4),
            ("let m: u8 = (~1) << c; return m as i64;", 9, 252),
            ("let m: i8 = -1 << c; return m as i64;", 9, -2),
            ("let m: i8 = -128 >> c; return m as i64;", 9, -64),
            ("let m: u8 = U << c; return m as i64;", 9, 2),
            (
                "let m: u8 = (1 << nine()) + two() + (1 << c); return m as i64;",
                9,
                6,
            ),
            ("let m: u8 = 1 << (1 << c); return m as i64;", 3, 1),
            ("let m: u8 = 200 >> 9; return m as i64 + c;", 0, 100),
            (
                "let mut d: i64 = c; let m: u8 = (1 << d) + { d = 1; 1 }; return m as i64;",
                9,
                3,
            ),
            (
                "let a: u8 = 200; let b: u8 = 0; return ((a | b) >> c) as i64;",
                9,
                100,
            ),
            (
                "let o: Option<u8> = None; return o.unwrap_or(1 << c) as i64;",
                9,
                2,
            ),
            (
                "let x: u8 = 7; let mut r: i64 = 0; for v in [x, 1 << c] { r = v as i64; } return r;",
                9,
                2,
            ),
            (
                "let x: u8 = 7; let r = if c > 9 { x } else { 1 << c }; return r as i64;",
                9,
                2,
            ),
            (
                "let m: u64 = (1 << c) >> 3; return m as i64;",
                63,
                1152921504606846976,
            ),
            (
                "let m: u64 = (1 << c) / 2; return m as i64;",
                63,
                4611686018427387904,
            ),
            ("return half(63, c) as i64;", 3, 1152921504606846976),
        ],
    );
}

/// The twins: a shift of 64 bits, a shift that no width changes, and a name of a type of its own.
#[test]
fn a_literal_without_a_narrow_place() {
    run(
        "shift_width_wide",
        "const U = 1;\n",
        &[
            ("let r = 1 << c; return r;", 33, 8589934592),
            ("return 1 << c;", 40, 1099511627776),
            ("let r: u64 = 1 << c; return r as i64;", 63, i64::MIN),
            ("let x: i64 = 2; return x + (1 << c);", 33, 8589934594),
            ("let m: u8 = 1 << 3; return m as i64 + c;", 0, 8),
            ("let m: u32 = 1 << 31; return m as i64 + c;", 0, 2147483648),
            (
                "let m: u16 = { let U: u8 = 200; U << c }; return m as i64;",
                9,
                144,
            ),
            ("let k: u8 = 3; let m: u8 = k << c; return m as i64;", 9, 6),
        ],
    );
}
