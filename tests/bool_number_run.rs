// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `bool` used as a number is a number of 64 bits, with `as` or without it.
//!
//! The cast of a parameter kept the kind `bool`, so the next operation was one of one bit:
//! `(a as i64) + (b as i64)` of two true gave 0, and a constant beside it was cut to one bit.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test bool_number_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build, assert_native_equal_or_refused};

/// A name, the body of `name(a, b, c)` and its value for `(true, true, false)`.
type Form = (&'static str, &'static str, i64);

const DECLS: &str = "struct P { n: i64, on: bool, off: bool }
const YES: bool = true
enum E { B(bool), N }
type Count = i64
fn pos(x: i64) -> bool { return x > 0 }
fn id(n: i64) -> i64 { return n }
fn two(x: i64, y: i64) -> i64 { return x * 10 + y }
fn pick<T>(t: T) -> i64 { return (t as i64) + 7 }
fn same<T>(x: T) -> T { return x }
";

/// Arithmetic on one and on two casts. Catches: the cast keeps the kind of the `bool`.
const ARITH: &[Form] = &[
    ("add", "return (a as i64) + (b as i64)", 2),
    ("add_const", "return (c as i64) + 5", 5),
    ("sub", "return (c as i64) - (a as i64)", -1),
    ("mul", "return (a as i64) * 5", 5),
    ("mul_two", "return ((a as i64) + 2) * ((b as i64) + 4)", 15),
    ("div", "return 100 / ((a as i64) + (b as i64))", 50),
    ("div_cast", "return (a as i64) * 9 / 3", 3),
    ("rem", "return 7 % ((a as i64) + 2)", 1),
    ("neg", "return -(a as i64)", -1),
    ("from_zero", "return 0 - (a as i64)", -1),
    ("unsigned", "return ((a as u64) + (b as u64)) as i64", 2),
    ("alias", "return (a as Count) + (b as Count)", 2),
    (
        "chain",
        "return (((a as i64) as u8) + ((b as i64) as u8)) as i64",
        2,
    ),
    ("usize", "return ((a as usize) + (b as usize)) as i64", 2),
    ("call_form", "return i64(a) + i64(b)", 2),
    (
        "typed_let",
        "let n: i64 = a\n return n + ((b as isize) as i64)",
        2,
    ),
    (
        "beside_i64",
        "let n: i64 = 3\n return (a as i64) * 10 + n",
        13,
    ),
];

/// A comparison and a bit operation. Catches: the constant is cut to one bit.
const BITS: &[Form] = &[
    ("lt", "if (a as i64) < 2 { return 1 }\n return 0", 1),
    ("le", "if (a as i64) <= 0 { return 1 }\n return 0", 0),
    ("gt", "if (a as i64) > 0 { return 1 }\n return 0", 1),
    ("ge", "if (c as i64) >= 2 { return 1 }\n return 0", 0),
    (
        "eq",
        "if (a as i64) + (b as i64) == 2 { return 1 }\n return 0",
        1,
    ),
    ("eq_odd", "if (a as i64) == 3 { return 1 }\n return 0", 0),
    ("ne", "if (c as i64) != 2 { return 1 }\n return 0", 1),
    ("and", "return (a as i64) & 3", 1),
    ("or", "return (a as i64) | 6", 7),
    ("xor", "return (a as i64) ^ 3", 2),
    ("shl", "return (a as i64) << 4", 16),
    ("shr", "return 64 >> (a as i64)", 32),
    ("shl_two", "return (a as i64) << (b as i64)", 2),
    ("of_bit_op", "return ((a & b) as i64) + ((a | c) as i64)", 2),
];

/// Where the number goes. Catches: a use that reads the kind of the source.
const USES: &[Form] = &[
    ("argument", "return two((a as i64) + 1, (b as i64) + 2)", 23),
    ("returned", "return id(a as i64) + id(b as i64)", 2),
    (
        "list",
        "let mut v: Vec<i64> = vec_new()\n v = vec_push(v, (a as i64) + 4)\n return vec_get(v, 0) + vec_get(v, 0)",
        10,
    ),
    (
        "field",
        "let p: P = P { n: (a as i64) + (b as i64), on: a, off: c }\n return p.n",
        2,
    ),
    (
        "index",
        "let xs: array<i64> = [10, 20, 30]\n return xs[a as i64] + xs[(a as i64) + (b as i64)]",
        50,
    ),
    (
        "bound",
        "let mut s: i64 = 0\n for i in 0..((a as i64) + 3) { s = s + (a as i64) + (b as i64) }\n return s",
        8,
    ),
    (
        "matched",
        "match (a as i64) + (b as i64) { 2 => { return 4 }, _ => { return 9 } }\n return 0",
        4,
    ),
    ("generic", "return pick(a) + (same(a) as i64)", 9),
];

/// What gave the `bool`. Catches: a `bool` that is not a parameter keeps one bit.
const SOURCES: &[Form] = &[
    ("call", "return (pos(1) as i64) + (pos(2) as i64)", 2),
    (
        "let_call",
        "let p = pos(1)\n let q = pos(2)\n return (p as i64) * 10 + (q as i64)",
        11,
    ),
    (
        "record",
        "let p: P = P { n: 0, on: a, off: c }\n return (p.on as i64) + (p.on as i64) + (p.off as i64)",
        2,
    ),
    (
        "payload",
        "match E::B(a) { E::B(x) => { return (x as i64) + 5 }, E::N => { return 0 } }\n return 0",
        6,
    ),
    (
        "element",
        "let v: array<bool> = [a, b]\n return (v[0] as i64) + (v[1] as i64)",
        2,
    ),
    (
        "over",
        "let v: array<bool> = [a, b, c]\n let mut s: i64 = 0\n for x in v { s = s * 10 + (x as i64) + (x as i64) }\n return s",
        220,
    ),
    (
        "assigned",
        "let mut x: bool = c\n x = a\n let mut y: bool = a\n y = pos(3)\n return (x as i64) + (y as i64)",
        2,
    ),
    (
        "assigned_parameter",
        "c = a\n return (c as i64) + (a as i64)",
        2,
    ),
    ("compare", "return ((a == b) as i64) + ((a != c) as i64)", 2),
    ("logic", "return ((a && b) as i64) + ((!c) as i64)", 2),
];

/// A `bool` that is a number without a cast. Catches: the operation runs at one bit, and a
/// constant beside it is cut to one bit, also for the name that a loop carries.
const NO_CAST: &[Form] = &[
    (
        "let_sum",
        "let n: i64 = a\n let m: i64 = b\n return n + m",
        2,
    ),
    ("let_const", "let n: i64 = c\n return n + 5", 5),
    ("ret_sum", "return a + b", 2),
    ("argument", "return two(a, b)", 11),
    (
        "field",
        "let p: P = P { n: a, on: b, off: c }\n return p.n + p.n",
        2,
    ),
    (
        "element",
        "let v: array<i64> = [a, b]\n return v[0] + v[1]",
        2,
    ),
    (
        "mut_assigned",
        "let mut n: i64 = 0\n n = a\n return n + n",
        2,
    ),
    (
        "mut_start",
        "let mut n: i64 = a\n n = n + 1\n n = n + 1\n return n",
        3,
    ),
    (
        "loop_add",
        "let mut s: i64 = 0\n let mut i: i64 = 0\n while i < 4 { s = s + a\n i = i + 1 }\n return s",
        4,
    ),
    (
        "loop_carry",
        "let mut s: i64 = a\n for i in 0..3 { s = s + 1 }\n return s",
        4,
    ),
    (
        "carry_eq",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if s == 1 { return 100 }\n return s",
        3,
    ),
    ("call_res", "return pos(1) + pos(2)", 2),
    ("cmp_sum", "let x: i64 = 7\n return (x > 1) + (x > 2)", 2),
    (
        "constant",
        "let n: i64 = YES\n let m: i64 = YES\n return n + m",
        2,
    ),
    (
        "to_i32",
        "let n: i32 = a\n let m: i32 = b\n return (n + m) as i64",
        2,
    ),
    (
        "to_u8",
        "let n: u8 = a\n let m: u8 = b\n return (n + m) as i64",
        2,
    ),
    (
        "i32_gt",
        "let t: i32 = 4\n let x: i64 = 7\n return ((x > 1) + t) as i64",
        5,
    ),
    ("neg", "let n: i64 = a\n return -n", -1),
    (
        "mul",
        "let n: i64 = a\n let m: i64 = b\n return n * m * 7",
        7,
    ),
    (
        "sub_neg",
        "let n: i64 = c\n let m: i64 = a\n return n - m",
        -1,
    ),
    (
        "div",
        "let n: i64 = a\n let m: i64 = b\n return (n + m) / m",
        2,
    ),
    ("rem", "let n: i64 = a\n return 7 % (n + n)", 1),
    (
        "lt",
        "let n: i64 = c\n let m: i64 = a\n if n < m { return 1 }\n return 0",
        1,
    ),
    (
        "gt",
        "let n: i64 = a\n let m: i64 = c\n if n > m { return 1 }\n return 0",
        1,
    ),
    (
        "eq_three",
        "let n: i64 = a\n if n == 3 { return 1 }\n return 0",
        0,
    ),
    ("and_three", "let n: i64 = a\n return n & 3", 1),
    ("or_six", "let n: i64 = a\n return n | 6", 7),
    ("xor_three", "let n: i64 = a\n return n ^ 3", 2),
    ("shl", "let n: i64 = a\n return n << 4", 16),
    (
        "shl_bools",
        "let n: i64 = a\n let m: i64 = b\n return n << m",
        2,
    ),
    ("shr", "let n: i64 = a\n return 64 >> n", 32),
    (
        "payload",
        "let o: Option<i64> = Some(a)\n match o { Some(x) => { return x + x }, None => { return 0 } }\n return 0",
        2,
    ),
    ("bit_then_sum", "return (a & b) + (a | c)", 2),
    ("logic_sum", "return (a && b) + (!c)", 2),
    (
        "not_num",
        "let n: i64 = a\n if !(n == 0) && (n != 0) { return 7 }\n return 0",
        7,
    ),
    (
        "bits_loop",
        "let mut s: i64 = a & b\n for i in 0..3 { s = s + 1 }\n return s",
        4,
    ),
    (
        "i32_over",
        "let t: i32 = 2147483647\n let n: i32 = t + a\n return n as i64",
        -2147483648,
    ),
    (
        "ordered_i32",
        "let t: i32 = -4\n if t < a { return 1 }\n return 0",
        1,
    ),
    (
        "logic_keep",
        "if a && !c && (a == b) && (a != c) && (a ^ c) && (a == true) && (c == false) { return 1 }\n return 0",
        1,
    ),
    (
        "carry_ne",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n if s != 1 { return 8 }\n return s",
        8,
    ),
    (
        "carry_bits",
        "let mut s: i64 = a\n for i in 0..2 { s = s + 1 }\n return (s & 1) * 100 + (s | 0) * 10 + (s ^ 1)",
        132,
    ),
];

/// `score()` is 1 when each form gives its value, else 10 and the number of the first that does not.
fn program(forms: &[Form]) -> String {
    let mut text = DECLS.to_string();
    let mut checks = String::new();
    for (n, (name, body, want)) in forms.iter().enumerate() {
        text.push_str(&format!(
            "fn form_{name}(a: bool, b: bool, c: bool) -> i64 {{\n {body}\n}}\n"
        ));
        checks.push_str(&format!(
            " if form_{name}(true, true, false) != {want} {{ return {} }}\n",
            10 + n
        ));
    }
    format!("{text}fn score() -> i64 {{\n{checks} return 1\n}}\n")
}

#[test]
fn arithmetic_on_a_cast_bool_is_64_bits_wide() {
    assert_both_true("bool_number_arith", &program(ARITH), &[]);
}

#[test]
fn a_comparison_and_a_bit_operation_keep_the_constant() {
    assert_both_true("bool_number_bits", &program(BITS), &[]);
}

#[test]
fn the_number_goes_where_each_number_goes() {
    assert_both_true("bool_number_uses", &program(USES), &[]);
}

#[test]
fn each_source_of_a_bool_casts_to_a_number() {
    assert_both_true("bool_number_sources", &program(SOURCES), &[]);
}

/// The programs that the native back end reads. Catches: two back ends with two numbers.
#[test]
fn the_native_back_end_gives_the_same_numbers() {
    let main = "fn mix(a: bool, n: i64) -> i64 { return (a as i64) * 10 + n }
fn sum(a: bool, b: bool) -> i64 { return (a as i64) + (b as i64) }
fn score() -> i64 {
    if mix(true, 3) != 13 { return 10 }
    if sum(true, true) != 2 { return 11 }
    return 1
}
";
    assert_native_equal_or_refused("bool_number_native", main, &[]);
    assert_both_true("bool_number_small", main, &[]);
}

#[test]
fn a_bool_used_as_a_number_without_a_cast_is_64_bits_wide() {
    assert_both_true("bool_number_no_cast", &program(NO_CAST), &[]);
}

/// A method parameter and a map. `mindc test` reads no `trait` and no map literal: built only.
#[test]
fn a_method_parameter_and_a_map_get_the_number() {
    let main = "struct S { k: i64 }
trait Adds { fn add(self, a: bool) -> i64 }
impl Adds for S { fn add(self, a: bool) -> i64 { return (a as i64) + (a as i64) + self.k } }
fn pos(x: i64) -> bool { return x > 0 }
fn score() -> i64 {
    let s: S = S { k: 30 }
    if s.add(true) != 32 { return 10 }
    let a: bool = pos(1)
    let mut m: map<i64, i64> = {}
    m.insert((a as i64) + 4, (a as i64) + 6)
    if m.get(5) != 7 { return 11 }
    return 1
}
";
    assert_build("bool_number_method", main, &[], 1);
}
