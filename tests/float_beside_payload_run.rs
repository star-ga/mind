// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float beside the payload of an `Option` or a `Result`. The payload holds an integer and is
//! read as one in a build, so the two gave the bits of the float as a number. The build makes the
//! payload a float where they meet, and `mindc test` and the build give the same value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test float_beside_payload_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, printed_text};

/// Mutant: the default of `unwrap_or` is not looked at, or the payload is not converted.
#[test]
fn a_float_default_gives_its_number() {
    let src = "fn none() -> Option<f64> { return None }
fn score() -> i64 {
    let n: Option<f64> = None
    let s: Option<f64> = Some(3)
    let r: Result<f64, i64> = Err(3)
    let w: Option<f32> = None
    let d: f32 = 4.5
    let a = n.unwrap_or(42.75) as i64
    let b = s.unwrap_or(1.5) * 2.0
    let c = r.unwrap_or(42.75) as i64
    let e = w.unwrap_or(d) as i64
    let f = none().unwrap_or(10.5) as i64
    return a + b as i64 + c + e + f
}";
    assert_both("float_side_default", src, &[], 104);
}

/// Mutant: the arms of a value `match` are not converted.
#[test]
fn a_float_arm_beside_a_payload_gives_its_number() {
    let src = "fn none() -> Option<f64> { return None }
fn some(n: i64) -> Option<f64> { return Some(n) }
fn pick(n: i64) -> i64 {
    let o: Option<f64> = if n == 0 { none() } else { some(n) }
    let v = match o { Some(x) => x, None => 42.75 }
    return v as i64
}
fn named(n: i64) -> i64 {
    let o: Option<f64> = if n == 0 { none() } else { some(n) }
    let v: f64 = match o { Some(x) => { let a: f64 = x; a } None => 42.75 }
    return v as i64
}
fn first() -> i64 {
    let r: Result<i64, f64> = Ok(5)
    let v = match r { Ok(x) => 9.5, Err(e) => e }
    return v as i64
}
fn second() -> i64 {
    let r: Result<i64, f64> = Err(7)
    let v = match r { Ok(x) => 9.5, Err(e) => e }
    return v as i64
}
fn either(n: i64) -> i64 {
    let o: Option<f64> = if n == 0 { none() } else { some(n) }
    let v = if o.is_some() { o.unwrap() } else { 42.75 }
    return v as i64
}
fn score() -> i64 {
    return pick(0) - pick(42) + named(0) + named(3) + first() + second() + either(0) - either(42)
}";
    assert_both("float_side_arm", src, &[], 61);
}

/// Mutant: the operand of `-x` stays the integer of the payload, and no engine builds it.
#[test]
fn the_minus_of_a_payload_is_the_minus_of_its_number() {
    let src = "fn below(o: Option<f64>) -> i64 {
    return match o { Some(x) => { let y = -x; if y < 0.0 { 1 } else { 2 } }, None => 5 }
}
fn score() -> i64 {
    let k: Option<f64> = Some(3)
    let n: Option<f64> = None
    return below(k) * 10 + below(n)
}";
    assert_both("float_side_minus", src, &[], 15);
}

/// Mutant: a `let` or an assignment of a float keeps the integer.
#[test]
fn a_float_name_that_takes_a_payload_holds_a_float() {
    let src = "fn kept(o: Option<f64>) -> i64 {
    let mut v: f64 = 42.75
    match o { Some(x) => { v = x } None => {} }
    return v as i64
}
fn tested(o: Option<f64>) -> i64 {
    let mut v: f64 = 42.75
    if o.is_some() { v = o.unwrap() }
    return v as i64
}
fn annotated(o: Option<f64>) -> i64 {
    let v: f64 = match o { Some(x) => { let a: f64 = x; a } None => 0.0 }
    return v as i64
}
fn twice(o: Option<f64>) -> i64 {
    match o { Some(x) => { let a: f64 = x; let b: f64 = a + 0.5; return (b * 2.0) as i64 } None => { return 9 } }
}
fn score() -> i64 {
    return kept(None) - kept(Some(42)) + tested(None) - tested(Some(2)) + annotated(Some(42))
        + twice(Some(3))
}";
    assert_both("float_side_name", src, &[], 89);
}

/// Mutant: an integer of such a name is printed or put into a sum as the bits of a float.
#[test]
fn a_converted_name_is_the_integer_in_a_sum() {
    let src = "fn score() -> i64 {
    let o: Option<f64> = Some(3)
    match o {
        Some(x) => {
            let a: f64 = x
            print(a)
            let again: Option<f64> = Some(a)
            return (again.unwrap_or(1.5) * 2.0) as i64
        }
        None => { return 9 }
    }
}";
    assert_both("float_side_sum", src, &[], 6);
}

/// Mutant: a value that became a float is given to `print` as a float (the back end stops).
#[test]
fn a_value_that_became_a_float_is_printed_as_its_integer() {
    let src = "fn score() -> i64 {
    let o = Some(3)
    let v: f64 = match o { Some(x) => x, None => 2.5 }
    print(v)
    let i = if o.is_some() { o.unwrap() } else { 2.5 }
    print(i)
    let u = o.unwrap_or(2.5)
    print(u)
    print(o.unwrap_or(2.5))
    return 1
}";
    if let Some(text) = printed_text("float_side_print", src) {
        assert_eq!(text, "3\n3\n3\n3\n");
    }
}

/// Mutant: a fraction is printed as a whole number.
#[test]
fn a_fraction_stops_the_print() {
    let src = "fn score() -> i64 {
    let o: Option<f64> = None
    print(o.unwrap_or(2.5))
    return 1
}";
    assert_build("float_side_fraction", src, &[], 77);
}

/// Mutant: a float parameter takes the integer of a payload (the back end stops).
#[test]
fn a_float_parameter_takes_a_payload() {
    let src = "fn twice(x: f64) -> i64 { return (x * 2.0) as i64 }
fn score() -> i64 {
    let o: Option<f64> = Some(3)
    let a: f64 = match o { Some(x) => x, None => 2.5 }
    let named = match o { Some(x) => twice(x), None => 0 }
    return twice(a) + twice(o.unwrap()) + named + twice(o.unwrap_or(2.5))
}";
    assert_both("float_side_argument", src, &[], 24);
}

/// Mutant: the operand of an operator keeps the integer (the back end stops with its own text).
#[test]
fn an_operator_on_a_payload_and_a_float_gives_its_number() {
    let src = "fn arm(o: Option<f64>) -> i64 {
    return match o { Some(x) => ((x + 1.5) * 2.0) as i64, None => 1 }
}
fn above(o: Option<f64>) -> i64 {
    return match o { Some(x) => if 40.5 < x { 4 } else { 2 }, None => 1 }
}
fn tried(r: Result<f64, i64>) -> Result<i64, i64> {
    let a = r? + 0.5
    return Ok((a * 2.0) as i64)
}
fn score() -> i64 {
    let t = match tried(Ok(4)) { Ok(x) => x, Err(e) => e }
    return arm(Some(41)) + above(Some(41)) + above(Some(40)) + t
}";
    assert_both("float_side_operator", src, &[], 100);
}

/// Mutant: an unsigned payload above the range of `i64` is converted as a signed one.
#[test]
fn an_unsigned_payload_converts_as_unsigned() {
    let src = "fn score() -> i64 {
    let big: u64 = 18446744073709551615
    let o: Option<u64> = Some(big)
    let v = match o { Some(x) => x, None => 0.5 }
    if v > 1.0 { return 7 }
    return 2
}";
    assert_build("float_side_unsigned", src, &[], 7);
}

/// Mutant: a float, or a `u64` at a float place, goes into a sum without a name.
#[test]
fn a_payload_that_can_not_be_read_is_refused_by_name() {
    let needles = ["a float stands beside the payload"];
    let float = "fn score() -> i64 {
    let o: Option<f64> = Some(5.5)
    return o.unwrap_or(42.75) as i64
}";
    assert_refused("float_side_float", float, &[], &needles);
    let unsigned = "fn score() -> i64 {
    let big: u64 = 18446744073709551615
    let o: Option<f64> = Some(big)
    return o.unwrap_or(0.5) as i64
}";
    assert_refused("float_side_wide", unsigned, &[], &needles);
}

#[test]
fn a_fraction_that_is_written_for_a_payload_is_refused_by_name() {
    let refused = |stem: &str, body: &str| {
        let src = format!("fn score() -> i64 {{ let o: Option<f64> = None\n{body} }}");
        assert_refused(stem, &src, &[], &["E6009", "a payload holds an integer"]);
    };
    let read = "if p.is_some() { return 3 }\nreturn 1";
    let direct = format!("let p: Option<f64> = Some(o.unwrap_or(9.5))\n{read}");
    refused("float_side_written", &direct);
    let named = format!("let x = o.unwrap_or(9.5)\nlet p: Option<f64> = Some(x)\n{read}");
    refused("float_side_written_name", &named);
    let arm =
        format!("let x = match o {{ Some(v) => v, None => -(0.5) }}\nlet p = Some(x)\n{read}");
    refused("float_side_written_arm", &arm);
    // The control: a whole number is held as the integer that it equals.
    let whole = "fn score() -> i64 { let o: Option<f64> = None
    let x = o.unwrap_or(9.0)
    let p: Option<f64> = Some(x)
    let q: Option<f64> = Some(o.unwrap_or(4.0))
    return p.unwrap_or(1.0) as i64 * 10 + q.unwrap_or(1.0) as i64 }";
    assert_both("float_side_whole", whole, &[], 94);
}

/// Mutant: a value that is not known counts as a fraction.
#[test]
fn a_value_that_is_not_known_is_held_for_a_payload() {
    let run = |stem: &str, top: &str, before: &str, none: &str| {
        let held = |name: &str, value: &str| {
            format!(
                "fn {name}(z: f64) -> i64 {{ {before}
    let o: Option<i64> = {value}
    let x: f64 = match o {{ Some(v) => v, None => {none} }}
    let q = Some(x)
    return match q {{ Some(k) => k as i64, None => 0 }} }}\n"
            )
        };
        let src = format!(
            "{top}{}{}fn score() -> i64 {{ return some(7.0) * 10 + none(7.0) }}",
            held("some", "Some(4)"),
            held("none", "None")
        );
        assert_both(stem, &src, &[], 47);
    };
    run("float_side_const", "const D: f64 = 7.0;\n", "", "D");
    run("float_side_let", "", "let d = 7.0", "d");
    let seven = "fn d() -> f64 { return 7.0 }\n";
    run("float_side_call", seven, "", "d()");
    run("float_side_parameter", "", "", "z");
    run("float_side_sum", "", "let h = 6.5", "h + 0.5");
}

/// Mutant: what can not be converted is accepted.
#[test]
fn what_can_not_be_converted_is_refused_by_name() {
    let needles = ["a float stands beside the payload", "x as f64"];
    let computed = "fn score() -> i64 {
    let o: Option<f64> = None
    return o.unwrap_or(1.5 + 1.0) as i64
}";
    assert_refused("float_side_computed", computed, &[], &needles);
    let back = "fn score() -> i64 {
    let o: Option<f64> = Some(3)
    let mut v = o.unwrap()
    if v > 1 { v = 42.75 }
    return v as i64
}";
    assert_refused("float_side_back", back, &[], &needles);
}

/// Mutant: a payload beside an integer, or an own enum, is converted.
#[test]
fn a_payload_without_a_float_beside_it_stays() {
    let src = "enum F { Has(f64), Not }
fn own(o: F) -> i64 {
    let v = match o { F::Has(x) => x, F::Not => 4.5 }
    return v as i64
}
fn score() -> i64 {
    let o: Option<i64> = None
    let f: f64 = match o { Some(x) => x as f64, None => 2.5 }
    let mut n: i64 = 1
    match o { Some(x) => { n = x } None => { n = 3 } }
    return own(F::Not) * 20 + own(F::Has(2.5)) * 10 + o.unwrap_or(1) + n + f as i64
}";
    assert_both("float_side_near", src, &[], 106);
}
