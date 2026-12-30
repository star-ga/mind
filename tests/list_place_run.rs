// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Right programs that a place of a list, a fixed array or an `f64` takes, and beside each group
//! a wrong one that stays refused.
//!
//! A constant that fits a part is taken and one over its width is refused; a literal above the
//! largest number is cut to the part, with a warning. A whole number in an `f64` place is that float. A row of a list of rows is read
//! in one step. The literal 0 is "no list" in a field, a parameter and a result. A narrow list
//! goes into a wider place while no write through the wider name is seen.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test list_place_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "list_place_run";

/// The declarations of a program, the body of `score` and the value that `score` returns.
type Right = (&'static str, &'static str, &'static str, i32);

const RIGHT: &[Right] = &[
    (
        "constants_that_fit_the_width",
        "const BIG: i64 = 200\n",
        "let a: array<u8> = [BIG, 1]\n let mut b: array<u8> = [1]\n b.push(BIG)\n \
         return a[0] as i64 + b[1] as i64;",
        400,
    ),
    (
        "literals_in_typed_places",
        "struct H { x: u8 }\nfn id(x: u8) -> i64 { return x as i64 }\nfn big() -> u8 { return 300 }\n",
        "let x: u8 = 300\n let h = H { x: 300 }\n \
         if x as i64 == 44 && h.x as i64 == 44 && id(300) == 44 && big() as i64 == 44 { return 1; }\n \
         return 2;",
        1,
    ),
    (
        "signed_and_unsigned_parts",
        "",
        "let a: array<i8> = [200, -129]\n let b: array<u32> = [-1, 2]\n let x: u32 = b[0]\n \
         if a[0] as i64 == -56 && a[1] as i64 == 127 && x as i64 == 4294967295 { return 1; }\n \
         return 2;",
        1,
    ),
    (
        "casts_in_typed_places",
        "struct H { x: u8 }\nfn id(x: u8) -> i64 { return x as i64 }\nfn big() -> u8 { return 300 as u8 }\n",
        "let x: u8 = 300 as u8\n let h = H { x: 300 as u8 }\n \
         if x as i64 == 44 && h.x as i64 == 44 && id(300 as u8) == 44 && big() as i64 == 44 { return 1; }\n \
         return 2;",
        1,
    ),
    (
        "casts_in_signed_and_unsigned_parts",
        "",
        "let a: array<i8> = [200 as i8, -129 as i8]\n let b: array<u32> = [-1 as u32, 2]\n let x: u32 = b[0]\n \
         if a[0] as i64 == -56 && a[1] as i64 == 127 && x as i64 == 4294967295 { return 1; }\n \
         return 2;",
        1,
    ),
    (
        "whole_numbers_as_floats",
        "struct S { x: f64 }\nfn half(x: f64) -> i64 { if x / 2.0 == 1.5 { return 1; }\n return 0 }\n\
         fn three() -> f64 { return 3 }\nfn tail() -> f64 { 3 }\n",
        "let a: f64 = 3\n let mut b: f64 = 1.0\n b = 3\n let s = S { x: 3 }\n \
         let f: [f64; 2] = [3, -3]\n let c: f64 = -3\n let mut n = half(3) + half(three()) + half(tail())\n \
         if a / 2.0 == 1.5 && b / 2.0 == 1.5 && s.x / 2.0 == 1.5 { n = n + 1; }\n \
         if f[0] / 2.0 == 1.5 && f[1] / 2.0 == -1.5 && c / 2.0 == -1.5 { n = n + 1; }\n return n;",
        5,
    ),
    (
        "whole_numbers_in_a_list_of_floats",
        "",
        "let a: array<f64> = [1, 2]\n return (a[0] + a[1]) as i64;",
        3,
    ),
    (
        "whole_numbers_pushed_on_a_list_of_floats",
        "",
        "let mut a: array<f64> = []\n a.push(1)\n a.push(2)\n return (a[0] + a[1]) as i64;",
        3,
    ),
    (
        "rows_of_names",
        "fn f(a: i64, b: i64) -> i64 {\n let m = [[a, b], [b, a]];\n m[1][0]\n}\n",
        "return f(3, 7);",
        7,
    ),
    (
        "rows_of_literals_and_of_a_parameter",
        "fn at(g: array<array<i64>>, i: i64) -> i64 { return g[1][i] }\n",
        "let r: array<i64> = [3, 4]\n let g: array<array<i64>> = [r, r]\n \
         let h: array<array<i64>> = [[1, 2], [6, 7]]\n return at(g, 1) * 10 + g[1][0] + h[1][0] * 100;",
        643,
    ),
    (
        "zero_for_no_list",
        "struct Node { kids: array<i64>, v: i64 }\nfn f(a: array<i64>) -> i64 { if a as i64 == 0 { return 7; }\n return 2 }\n\
         const NONE: i64 = 0\nfn none() -> array<i64> { return NONE }\n",
        "let n = Node { kids: 0, v: 1 }\n let a: array<i64> = none()\n \
         if a as i64 == 0 && n.kids as i64 == 0 { return f(0) + n.v; }\n return 2;",
        8,
    ),
    (
        "zero_for_a_vec_that_is_filled_later",
        "",
        "let mut v: Vec<i64> = 0\n v = vec_new()\n v = vec_push(v, 3)\n return vec_get(v, 0);",
        3,
    ),
    (
        "zero_compared_and_assigned",
        "",
        "let mut v: Vec<i64> = 0\n v = 0\n let a: array<i64> = 0\n if v == 0 && a as i64 == 0 { return 1; }\n return 0;",
        1,
    ),
    (
        "narrow_list_only_read",
        "fn first(a: array<i64>) -> i64 { return a[0] }\nfn made() -> array<i64> { let a: array<u8> = [200, 1]\n return a }\n",
        "let a: array<u8> = [200, 1]\n let b: array<i64> = a\n let c: array<i64> = made()\n \
         return first(a) + b[0] + c[0];",
        600,
    ),
    (
        "narrow_list_to_a_parameter",
        "fn first(x: array<i64>) -> i64 { return x[0]; }\n",
        "let a: array<u8> = [3]\n return first(a);",
        3,
    ),
    (
        "zero_in_a_field_beside_a_number",
        "struct S { xs: array<i64>, n: i64 }\n",
        "let s: S = S { xs: 0, n: 5 }\n return s.n;",
        5,
    ),
    (
        "a_list_or_zero_that_is_passed_on",
        "fn f(x: array<i64>) -> i64 { if x as i64 == 0 { return 7; }\n return x[0] }\n",
        "let a: array<i64> = [3, 4]\n let c = 2\n let r = if c == 1 { a } else { 0 }\n return f(r);",
        7,
    ),
    (
        "narrow_list_read_through_a_field",
        "struct B { xs: array<i64> }\n",
        "let v: array<u8> = [5]\n let b = B { xs: v }\n return b.xs[0];",
        5,
    ),
    (
        "a_write_to_another_binding_of_the_name",
        "fn rd(v: array<i64>) -> i64 { let a = v[0]\n let v: array<i64> = []\n v.push(1)\n return a }\n",
        "let v: array<u8> = [5]\n return rd(v);",
        5,
    ),
    (
        "both_arms_give_a_list",
        "fn head(x: array<i64>) -> i64 { return x[0]; }\n",
        "let a: array<i64> = [3, 4]\n let b: array<i64> = [7]\n let c = 1\n let r = match c { 1 => a, _ => b }\n return head(r);",
        3,
    ),
];

fn program(items: &str, body: &str) -> String {
    format!("{items}fn score() -> i64 {{\n    {body}\n}}\n")
}

#[test]
fn a_right_program_keeps_its_value() {
    let mut wrong = Vec::new();
    for (name, items, body, want) in RIGHT {
        let source = format!(
            "{}fn main() -> i64 {{ if score() == {want} {{ return 1; }}\n return 2; }}\n",
            program(items, body)
        );
        let (rc, out) = legs::check(T, name, &source);
        if rc != 0 {
            wrong.push(format!("{name}: check {out}"));
            continue;
        }
        match legs::mlir_exit(T, name, &source) {
            Some(status) if status != 1 => wrong.push(format!("{name}: the build gives {status}")),
            _ => {}
        }
        let test = format!(
            "{}#[test]\nfn t() {{ assert score() == {want}; }}\n",
            program(items, body)
        );
        let (rc, out) = legs::eval_test(T, name, &test);
        if rc != 0 || !out.contains("1 passed; 0 failed") {
            wrong.push(format!("{name}: test {out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A name, the declarations, the body of `score`, and words of the refusal.
type Wrong = (&'static str, &'static str, &'static str, &'static str);

const SHARED: &str = "so its element type cannot change";

const WRONG: &[Wrong] = &[
    (
        "a_constant_over_the_width",
        "const BIG: i64 = 300\n",
        "let a: array<u8> = [BIG, 1]\n return a[0] as i64;",
        "E2001",
    ),
    (
        "a_wider_result",
        "fn big() -> i64 { return 300 }\n",
        "let a: array<u8> = [big()]\n return a[0] as i64;",
        "E2001",
    ),
    (
        "an_integer_variable_for_a_float",
        "",
        "let n: i64 = 3\n let x: f64 = n\n return x as i64;",
        "E2015",
    ),
    (
        "a_number_for_a_list_field",
        "struct Node { kids: array<i64>, v: i64 }\n",
        "let n = Node { kids: 5, v: 1 }\n return n.v;",
        "cannot hold a number",
    ),
    (
        "a_number_for_a_list_variable",
        "",
        "let a: array<i64> = 5\n return a[0];",
        "cannot hold a number",
    ),
    (
        "written_through_a_wider_field",
        "struct B { xs: array<i64> }\n",
        "let a: array<i32> = [1, 2]\n let b = B { xs: a }\n b.xs[0] = 5000000000\n return a[0] as i64;",
        SHARED,
    ),
    (
        "written_through_a_wider_name",
        "",
        "let a: array<i32> = [1, 2]\n let mut b: array<i64> = a\n b[0] = 5000000000\n return a[0] as i64;",
        SHARED,
    ),
    (
        "pushed_in_a_called_function",
        "fn add(a: array<i64>) -> i64 { a.push(5000000000)\n return 0 }\n",
        "let a: array<i32> = [1, 2]\n add(a)\n return a[2] as i64;",
        SHARED,
    ),
    (
        "handed_on_to_one_that_writes",
        "fn inner(a: array<i64>) -> i64 { a[0] = 5000000000\n return 0 }\nfn outer(a: array<i64>) -> i64 { return inner(a) }\n",
        "let a: array<i32> = [1, 2]\n return outer(a);",
        SHARED,
    ),
    (
        "a_list_or_a_number",
        "",
        "let a: array<i64> = [3, 4]\n let c = 2\n let r = match c { 1 => a, _ => 7 }\n return r[0];",
        "one arm of this value gives a list",
    ),
    (
        "a_list_or_a_number_of_an_if",
        "",
        "let a: array<i64> = [3, 4]\n let c = 2\n let r = if c == 1 { a } else { 7 }\n return r[0];",
        "one arm of this value gives a list",
    ),
];

#[test]
fn a_wrong_program_stays_refused() {
    let mut wrong = Vec::new();
    for (name, items, body, words) in WRONG {
        let (rc, out) = legs::check(T, name, &program(items, body));
        if rc == 0 || !out.contains(words) {
            wrong.push(format!("{name}: rc {rc}\n{out}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A literal above the largest number of its place has one warning; a negative one and one that
/// writes its bits have none.
#[test]
fn a_literal_above_its_place_is_warned_once() {
    for (name, body, warns) in [
        ("in_a_let", "let x: u8 = 300\n return 0;", 1),
        ("in_a_map", "let m: map<i64, u8> = {1: 300}\n return 0;", 1),
        ("negative", "let a: array<u32> = [-1]\n return 0;", 0),
        ("in_an_argument", "return id(300);", 1),
        ("bits", "let a: array<i8> = [0xFF]\n return 0;", 0),
        ("in_a_c_argument", "return labs(300);", 1),
    ] {
        let c = "extern \"C\" { fn labs(x: u8) -> i64; }\nfn id(x: u8) -> i64 { return 0 }\n";
        let (rc, out) = legs::check(T, name, &program(c, body));
        let found = out.matches("is above the largest").count();
        assert_eq!((rc, found), (0, warns), "{name}: {out}");
    }
}

/// A literal outside of its place is named one time, with the cast to write: release 0.11 refuses it. One
/// that writes its bits stands where the place has that many.
#[test]
fn a_literal_outside_of_its_place_waits_for_its_refusal() {
    for (name, body, cast) in [
        ("in_a_let", "let x: u8 = 300\n return 0;", "`300 as u8`"),
        (
            "in_a_map",
            "let m: map<i64, u8> = {1: 300}\n return 0;",
            "`300 as u8`",
        ),
        (
            "negative",
            "let a: array<u32> = [-3000000000]\n return 0;",
            "`-3000000000 as u32`",
        ),
        ("in_an_argument", "return id(300);", "`300 as u8`"),
        ("bits", "let a: array<i8> = [0xFF]\n return 0;", ""),
        (
            "more_bits",
            "let a: array<i8> = [0x1FF]\n return 0;",
            "`511 as i8`",
        ),
        ("in_a_c_argument", "return labs(300);", "`300 as u8`"),
    ] {
        let c = "extern \"C\" { fn labs(x: u8) -> i64; }\nfn id(x: u8) -> i64 { return 0 }\n";
        // The test above has programs with these names.
        let (rc, out) = legs::check(T, &format!("{name}_waits"), &program(c, body));
        let waits = usize::from(!cast.is_empty());
        let found = out.matches("release 0.11 refuses it (E2408)").count();
        assert_eq!((rc, found), (0, waits), "{name}: {out}");
        assert!(out.contains(cast), "{name}: {out}");
    }
}

/// `-1` is all bits of a type without a sign: 0.10 took it, so it is a warning that names the cast.
#[test]
fn a_number_below_zero_in_a_list_without_a_sign_is_a_warning() {
    let source = program("", "let a: array<u32> = [-1]\n return 0;");
    let (rc, out) = legs::check(T, "minus_one", &source);
    assert_eq!((rc, out.matches("E2408").count()), (0, 0), "{out}");
    assert_eq!(out.matches("value_change").count(), 1, "{out}");
    assert!(out.contains("`-1 as u32`"), "{out}");
}

/// No build stores a float in a list that grows: the build alone refuses it.
#[test]
fn a_float_in_a_list_is_refused_by_the_build_alone() {
    let body = "let mut a: array<f64> = []\n a.push(1.5)\n return 0;";
    let source = format!(
        "{}fn main() -> i64 {{ return score(); }}\n",
        program("", body)
    );
    let (rc, out) = legs::check(T, "float_list", &source);
    assert_eq!(rc, 0, "{out}");
    let path = common::scratch_dir(T).join("float_list.mind");
    let exe = path.with_extension("bin");
    let _ = std::fs::remove_file(&exe);
    let built = std::process::Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&path)
        .output()
        .expect("spawn mindc build");
    assert!(!built.status.success() && !exe.exists());
}
