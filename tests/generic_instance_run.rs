// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The instance of a generic function has the type of its arguments everywhere, under
//! `mindc test` and in a built program.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test generic_instance_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, check};

/// Mutant: the body of an instance keeps `T`, or only the first type parameter is bound.
#[test]
fn the_type_is_written_through_the_body() {
    let in_a_loop = "fn bump<T>(x: T) -> i64 {
    let mut out: i64 = 0
    for i in 0..1 {
        let mut r: T = x
        r = r + 1
        out = r as i64
    }
    return out
}
fn score() -> i64 { let a: u8 = 255
    if bump(a) == 0 { return 1 }
    return 2 }";
    assert_both("generic_in_a_loop", in_a_loop, &[], 1);
    let in_a_container = "fn half<T>(x: T) -> T { let v: array<T> = [x]
    v[0] / 2 }
fn score() -> i64 { let a: u64 = 18446744073709551614
    (half(a) >> 56) as i64 }";
    assert_both("generic_in_a_container", in_a_container, &[], 127);
    let second = "fn half<A, B>(x: B) -> B { x / 2 }
fn score() -> i64 { let a: u64 = 18446744073709551614
    (half(a) >> 56) as i64 }";
    assert_both("generic_second_parameter", second, &[], 127);
}

/// Mutant: the generic function of a `module` block is not registered, or the result of a
/// generic call inside a generic call has no type.
#[test]
fn a_call_is_resolved_wherever_it_stands() {
    let in_a_module = "module m { fn id<T>(x: T) -> T { x } }
fn score() -> i64 { let a: f64 = id(2.5)
    (a * 2.0) as i64 }";
    assert_both("generic_in_a_module", in_a_module, &[], 5);
    let nested = "fn inc<T>(x: T) -> T { x + 1 }
fn two<T>(x: T) -> T { inc(inc(x)) }
fn val() -> i64 { let a: u8 = 254
    let b: i64 = 254
    (two(a) as i64) * 1000 + two(b) }
fn score() -> i64 { if val() == 256 { return 1 }
    return 2 }";
    assert_both("generic_in_a_generic", nested, &[], 1);
}

/// Mutant: `mindc test` runs the template at `f32`, or a `[T; N]` literal gives no type.
#[test]
fn the_width_of_the_argument_is_the_width_of_the_instance() {
    let single = "fn sq<T>(x: T) -> T { return x * x }
fn sq32(x: f32) -> f32 { return x * x }
fn score() -> i64 {
    let x: f32 = 0.1
    let a = sq(x)
    let b = sq32(x)
    if a > b { return 2 }
    if a < b { return 3 }
    return 1
}";
    assert_both("generic_at_f32", single, &[], 1);
    let fixed = "fn top<T>(x: [T; 2]) -> i64 {
    if x[0] > 5 { return 1 }
    return 2
}
fn score() -> i64 { let v: u64 = 18446744073709551610
    return top([v, 1]) }";
    assert_both("generic_fixed_array", fixed, &[], 1);
}

/// Mutant: the receiver does not count as an argument, so the types move by one place.
#[test]
fn a_method_binds_its_type_from_the_receiver_on() {
    let pick = "struct H { k: i64 }
fn h_pick<T>(h: H, x: T) -> T { return x }
fn score() -> i64 { let h = H { k: 1 }
    let b: u64 = 18446744073709551615
    if h.pick(b) > 5 { return 1 }
    return 2 }";
    assert_both("generic_method_result", pick, &[], 1);
    let big = "struct S { a: i64 }
fn s_big<T>(s: S, x: T) -> i64 {
    if x > 5 { return s.a }
    return 2
}
fn score() -> i64 { let s = S { a: 1 }
    let v: u64 = 18446744073709551610
    return s.big(v) }";
    assert_both("generic_method_body", big, &[], 1);
}

/// Mutant: two arguments of one `T` with two types give an instance anyway. The neighbour
/// with a small number beside a `u8` is right.
#[test]
fn two_arguments_of_one_type_have_to_agree() {
    let two = "fn first<T>(a: T, b: T) -> T { a }
fn score() -> i64 { let a: u8 = 7
    let b: i64 = 9
    first(a, b) as i64 }";
    assert_refused("generic_two_types", two, &[], &["cannot be monomorphized"]);
    let number = "fn sum<T>(a: T, b: T) -> T { a + b }
fn score() -> i64 { let a: u8 = 255
    sum(a, 8) as i64 }";
    assert_both("generic_number_beside_u8", number, &[], 7);
}

/// Mutant: a literal beside a `T` gives an `i64` although a list, an `Option`, a map or a result
/// holds another type for `T`: the elements are read with a sign and do not wrap.
#[test]
fn a_part_of_an_argument_gives_the_type() {
    let over = "fn over<T>(v: array<T>, limit: T) -> i64 {
    if v[0] > limit { return 1 }
    return 2
}";
    let list = "fn score() -> i64 { let a: array<u64> = [18446744073709551610]
    return over(a, 5) }";
    assert_both("generic_part_list", &format!("{over}\n{list}"), &[], 1);
    let result = "fn made() -> array<u64> { return [18446744073709551610] }
fn score() -> i64 { return over(made(), 5) }";
    assert_both("generic_part_result", &format!("{over}\n{result}"), &[], 1);
    let wraps = "fn mid<T>(v: array<T>, x: T) -> T { return (v[0] + x) / 2 }
fn score() -> i64 { let v: array<u8> = [200]
    return mid(v, 100) as i64 }";
    assert_both("generic_part_wraps", wraps, &[], 22);
    let half = "fn half_or<T>(o: Option<T>, d: T) -> T {
    return match o { Some(v) => v / 2, None => d }
}
fn score() -> i64 { let a: Option<u64> = Some(18446744073709551610)
    let r = half_or(a, 1)
    return (r >> 57) as i64 }";
    assert_both("generic_part_option", half, &[], 63);
    let map = "fn over<T>(m: map<i64, T>, limit: T) -> i64 {
    if m.get(1) > limit { return 1 }
    return 2
}
fn score() -> i64 { let mut m: map<i64, u64> = {}
    m.insert(1, 18446744073709551610)
    return over(m, 5) }";
    assert_build("generic_part_map", map, &[], 1);
}

/// Mutant: a part of an unknown type, or of another one than the argument beside it, gives an
/// instance anyway. A literal and `None` say nothing about the type and are right.
#[test]
fn a_part_of_an_unknown_type_is_refused() {
    let first = "fn first<T>(v: array<T>, d: T) -> T {
    if v.len() > 0 { return v[0] }
    return d
}";
    let field = "struct S { xs: array<u8> }
fn score() -> i64 { let s = S { xs: [200] }
    return first(s.xs, 100) as i64 }";
    let refused = |stem: &str, main: &str| {
        let main = format!("{first}\n{main}");
        assert_refused(stem, &main, &[], &["cannot be monomorphized"]);
    };
    refused("generic_part_unknown", field);
    let two = "fn score() -> i64 { let a: array<u64> = [7]
    let d: i64 = 5
    return first(a, d) as i64 }";
    refused("generic_part_two_types", two);
    let literal = format!("{first}\nfn score() -> i64 {{ return first([7, 1], 5) }}");
    assert_both("generic_part_literal", &literal, &[], 7);
    let none = "fn or<T>(o: Option<T>, d: T) -> T { return match o { Some(v) => v, None => d } }
fn score() -> i64 { return or(None, 9) }";
    assert_both("generic_part_none", none, &[], 9);
}

/// Mutant: an alias of the file is read in the place of a type parameter of its name.
#[test]
fn a_type_parameter_hides_an_alias_of_its_name() {
    let float = "type R = f64
fn id<R>(x: R) -> R { return x }
fn score() -> i64 { let n: i64 = id(5)
    let half: R = 2.5
    return n * 10 + (half * 2.0) as i64 }";
    assert_both("generic_alias_float", float, &[], 55);
    let narrow = "type R = u8
fn id<R>(x: R) -> R { return x }
fn first<R>(v: array<R>, d: R) -> R { let one: R = v[0]
    if v.len() > 0 { return one }
    return d }
fn cut(x: R) -> i64 { return x as i64 }
fn score() -> i64 { let v: array<i64> = [400]
    let d: i64 = 3
    return id(300) + first(v, d) + cut(7) - 600 }";
    assert_both("generic_alias_narrow", narrow, &[], 107);
    let two = "type A = u8
type B = u8
fn second<A, B>(a: A, b: B) -> B { return b }
fn score() -> i64 { if second(7, 300) == 300 { return 30 }
    return 4 }";
    assert_both("generic_alias_two", two, &[], 30);
    let (status, said) = check("generic_alias_quiet", narrow, &[]);
    assert!(status == 0 && !said.contains("narrowing"), "{said}");
}
