// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of an operand that an assignment, a length, an alias, a range or a container gives.
//! A submodule of `int_types_run`.

use crate::common::project_parity::{Outcome, assert_both, assert_refused, eval_outcome};

pub(crate) fn both(rows: &[(&str, &str, &str, i64)]) {
    for (name, before, body, want) in rows {
        let main = format!("{before}\nfn score() -> i64 {{ let mut s: i64 = 1; {body} }}");
        assert_both(&format!("width_{name}"), &main, &[], *want);
    }
}

/// `mindc test` gives `want`; the build gives it too or refuses the program by name.
fn eval_and_refused(rows: &[(&str, &str, &str, i64, &str)]) {
    for (name, before, body, want, key) in rows {
        let main = format!("{before}\nfn score() -> i64 {{ {body} }}");
        let right = format!(
            "{before}\nfn value() -> i64 {{ {body} }}\n\
             fn score() -> i64 {{ if value() == {want} {{ return 1; }} return 0; }}"
        );
        let stem = format!("width_{name}");
        let outcome = eval_outcome(&stem, &right, &[]);
        assert!(matches!(outcome, Outcome::Score(1)), "{stem}: mindc test");
        assert_refused(&stem, &main, &[], &[key]);
    }
}

/// An operand that assigns a variable has a `let` of its own. A literal value of it takes the
/// type of the other operand, as it does without the assignment.
#[test]
fn a_literal_behind_an_assignment_has_the_type_of_the_other_operand() {
    let sum = |ty: &str, a: &str, b: &str, rest: &str| {
        format!(
            "let a: {ty} = {a}; return ((a + (if s > 0 {{ s = 2; {b} }} else {{ 50 }})) {rest}) as i64;"
        )
    };
    let rows = [
        ("u8", sum("u8", "200", "100", "/ 3"), 14),
        ("u16", sum("u16", "60000", "10000", "/ 100"), 44),
        ("u32", sum("u32", "4000000000", "1000000000", "/ 10000000"), 70),
        (
            "i32",
            sum("i32", "2000000000", "1000000000", "/ 100000000 + 100"),
            88,
        ),
        ("i8", sum("i8", "100", "100", "/ 8 + 50"), 43),
        (
            "match",
            "let a: u16 = 60000; return ((a + (match s { 1 => { s = 2; 10000 }, _ => 50, })) / 100) as i64;"
                .to_string(),
            44,
        ),
        (
            "left",
            "let a: u8 = 200; return (((if s > 0 { s = 2; 100 } else { 50 }) + a) / 3) as i64;"
                .to_string(),
            14,
        ),
        (
            "compare",
            "let a: u8 = 200; if a + (if s > 0 { s = 2; 100 } else { 50 }) > 100 { return 1; } return 2;"
                .to_string(),
            2,
        ),
        (
            "wide",
            "let a: u8 = 200; let w: i64 = 100; return (a + (if s > 0 { s = 2; w } else { 50 })) / 4;"
                .to_string(),
            75,
        ),
        (
            "two",
            "return ({ s = 2; 200 } + { s = 3; 100 }) / 3;".to_string(),
            100,
        ),
    ];
    for (name, body, want) in rows {
        both(&[(name, "", &body, want)]);
    }
}

#[test]
fn a_length_beside_a_narrow_operand_is_not_cut() {
    let list = "let a: array<i64> = [1, 2, 3]; let u: u8 = 255;";
    for (name, value) in [
        ("field", "a.length"),
        ("method", "a.length()"),
        ("len", "a.len()"),
    ] {
        let body = format!("{list} return ({value} + u) / 2;");
        both(&[(&format!("length_{name}"), "", &body, 129)]);
    }
    both(&[
        (
            "length_part",
            "struct H { v: array<i64> }",
            "let h = H { v: [1, 2, 3] }; let u: u8 = 255; return (h.v.length + u) / 2;",
            129,
        ),
        (
            "length_text",
            "",
            "let t: String = \"abc\"; let u: u8 = 255; return (t.len() + u) / 2;",
            129,
        ),
    ]);
}

/// Before, `mindc test` ran no conversion for a cast to an alias.
#[test]
fn a_cast_to_an_alias_is_a_cast_to_its_target() {
    both(&[
        (
            "alias_u8",
            "type W = u8;",
            "let n: i64 = 300; return ((n as W) / 4) as i64;",
            11,
        ),
        (
            "alias_u64",
            "type W = u64;",
            "let n: i64 = -1; if (n as W) > 5 { return 1; } return 0;",
            1,
        ),
        (
            "alias_i32",
            "type W = i32;",
            "let n: i64 = 4294967295; return (n as W) as i64 + 8;",
            7,
        ),
        (
            "alias_f32",
            "type W = f32;",
            "let n: i64 = 16777217; return ((n as W) as f64) as i64 - 16777200;",
            16,
        ),
        (
            "alias_of_alias",
            "type W = u8;\ntype V = W;",
            "let n: i64 = 300; return ((n as V) / 4) as i64;",
            11,
        ),
    ]);
}

#[test]
fn a_range_with_u64_bounds_counts_unsigned() {
    let top = "let b: u64 = 18446744073709551610;";
    let stop = "{ n = n + 1; if n == 5 { break; } } return n;";
    both(&[
        (
            "range_names",
            "",
            &format!("{top} let a: u64 = 0; let mut n: i64 = 0; for i in a..b {stop}"),
            5,
        ),
        (
            "range_literal",
            "",
            &format!("{top} let mut n: i64 = 0; for i in 0..b {stop}"),
            5,
        ),
        (
            "range_top",
            "",
            "let a: u64 = 18446744073709551610; let b: u64 = 18446744073709551613; \
             let mut n: i64 = 0; for i in a..b { if i > 5 { n = n + 1; } } return n;",
            3,
        ),
        (
            "range_empty",
            "",
            &format!(
                "{top} let a: u64 = 9; let mut n: i64 = 7; for i in b..a {{ n = 8; }} return n;"
            ),
            7,
        ),
        (
            "range_signed",
            "",
            "let mut n: i64 = 5; for i in -2..2 { n = n + i; } return n;",
            3,
        ),
    ]);
}

/// The type parameter of a generic function has its type in an array and an `Option` too. The
/// build refuses these calls, but not one with a literal beside a value of the type.
#[test]
fn a_type_parameter_in_a_container_keeps_its_type() {
    let array = "let a: array<u64> = [18446744073709551610, 1];";
    let key = "unresolved_generic";
    eval_and_refused(&[
        (
            "given_array",
            "fn big<T>(x: array<T>) -> i64 { if x[0] > 5 { return 1; } return 0; }",
            &format!("{array} return big(a);"),
            1,
            key,
        ),
        (
            "given_let",
            "fn big<T>(x: array<T>) -> i64 { let y: T = x[0]; if y > 5 { return 1; } return 0; }",
            &format!("{array} return big(a);"),
            1,
            key,
        ),
        (
            "given_each",
            "fn big<T>(x: array<T>) -> i64 { let mut n: i64 = 0; for v in x { if v > 5 { n = n + 1; } } return n; }",
            &format!("{array} return big(a);"),
            1,
            key,
        ),
        (
            "given_option",
            "fn big<T>(x: Option<T>) -> i64 { return match x { Some(v) => if v > 5 { 1 } else { 0 }, None => 7, }; }",
            "let a: Option<u64> = Some(18446744073709551610); return big(a);",
            1,
            key,
        ),
        (
            "given_result",
            "fn first<T>(x: array<T>) -> T { return x[0]; }",
            &format!("{array} if first(a) > 5 {{ return 1; }} return 0;"),
            1,
            key,
        ),
    ]);
    both(&[
        (
            "vector",
            "",
            "let xs: Vec<u64> = [18446744073709551610, 9]; let mut n: i64 = 0; \
             for v in xs { if v > 100 { n = n + 1; } } return n;",
            1,
        ),
        (
            "given_literal_first",
            "fn add<T>(x: T, y: T) -> T { return x + y; }",
            "let a: u8 = 200; return (add(100, a) / 4) as i64;",
            11,
        ),
    ]);
}

/// The count of a 32-bit shift is taken modulo 32, and an `i32` with a `u32` has 64 bits.
#[test]
fn a_32_bit_shift_and_a_mixed_sum_have_their_width() {
    both(&[
        (
            "shift_32",
            "",
            "let a: u32 = 5; return (a << 32) as i64;",
            5,
        ),
        (
            "shift_right",
            "",
            "let a: u32 = 4294967295; let n: i64 = 33; return if a >> n == 2147483647 { 1 } else { 0 };",
            1,
        ),
        (
            "shift_left",
            "",
            "let a: i32 = 1; let n: i64 = 33; return (a << n) as i64;",
            2,
        ),
        (
            "mixed",
            "",
            "let a: i32 = 2147483647; let b: u32 = 1; if a + b > 2147483647 { return 1; } return 0;",
            1,
        ),
    ]);
}
