// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Fixed arrays of narrow integers: a literal, a `let`, a parameter, a result, a field and a
//! store give one value on the build and in `mindc test`, a read widens by the sign of the
//! element type, and a `[i32; N]` / `[u32; N]` slot of a signature keeps 4-byte elements.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;

use common::project_parity::{assert_both, assert_refused};
use libmind::eval::lower::lower_to_ir;
use libmind::mlir::lower_ir_to_mlir;
use libmind::parser;

/// Eight checks of one element type `T` with the values `LO` and `HI`.
const WIDTH: &str = r#"
fn pick(p: [T; 3], i: i64) -> i64 { p[i] as i64 }
fn made(x: T) -> [T; 3] { let a: [T; 3] = [x, 2, 3]; a }
fn back(p: [T; 3]) -> [T; 3] { p }
fn said(p: [T; 3]) -> [T; 3] { return p; }
fn score() -> i64 {
    let a: [T; 3] = [LO, HI, 3];
    let x: T = HI;
    let mut n: i64 = 0;
    if pick([LO, HI, 3], 0) == LO { n = n + 1; }
    if pick(a, 1) == HI { n = n + 1; }
    let b: [T; 3] = [x, 2, 3];
    if pick(b, 0) == HI { n = n + 1; }
    let c: [T; 3] = made(x);
    if pick(c, 0) == HI { n = n + 1; }
    let d: [T; 3] = back(a);
    if pick(d, 0) == LO { n = n + 1; }
    let e: [T; 3] = said(c);
    if e[0] as i64 == HI { n = n + 1; }
    let mut m: [T; 3] = [0, 0, 0];
    let mut i: i64 = 1;
    m[i] = x;
    if m[1] as i64 == HI { n = n + 1; }
    let mut s: i64 = 0;
    let mut k: i64 = 0;
    while k < 3 { s = s + pick(a, k); k = k + 1; }
    if s == LO + HI + 3 { n = n + 1; }
    return n;
}
"#;

fn width(ty: &str, lo: &str, hi: &str) {
    let program = WIDTH
        .replace("T;", &format!("{ty};"))
        .replace("x: T", &format!("x: {ty}"))
        .replace("LO", lo)
        .replace("HI", hi);
    assert_both(&format!("narrow_array_{ty}"), &program, &[], 8);
}

#[test]
fn signed_elements_keep_their_values() {
    width("i8", "-128", "127");
    width("i16", "-32768", "32767");
    width("i32", "-2147483648", "2147483647");
}

#[test]
fn unsigned_elements_are_read_without_a_sign() {
    width("u8", "1", "255");
    width("u16", "1", "65535");
    width("u32", "1", "4294967295");
}

#[test]
fn a_narrow_number_and_a_comparison_go_into_wide_cells() {
    let program = r#"
fn h(x: i32, y: u32) -> i64 {
    let mut a: [i64; 3] = [x, y, 0];
    a[2] = x;
    a[0] + a[1] + a[2]
}
fn score() -> i64 { return h(-3, 4294967295) - 4294967280; }
"#;
    assert_both("narrow_array_wide_cells", program, &[], 9);
}

#[test]
fn a_float_array_literal_is_an_argument() {
    for ty in ["f32", "f64"] {
        let program = format!(
            "fn f(p: [{ty}; 3]) -> i64 {{ p[1] as i64 }}\n\
             fn score() -> i64 {{ let a: [{ty}; 3] = [4.0, 5.0, 6.0]; \
             return f([1.0, 2.0, 3.0]) * 10 + f(a); }}\n"
        );
        assert_both(&format!("narrow_array_{ty}"), &program, &[], 25);
    }
}

#[test]
fn a_field_of_a_narrow_array_goes_into_a_parameter() {
    let program = r#"
struct S { a: [i16; 3] }
fn pick(p: [i16; 3]) -> i64 { p[2] as i64 }
fn score() -> i64 {
    let mut s = S { a: [1, 2, 3] };
    s.a[2] = 9;
    let v: [i16; 3] = s.a;
    return pick(v);
}
"#;
    assert_both("narrow_array_field", program, &[], 9);
    let wide = r#"
struct S { a: [i32; 3] }
fn score() -> i64 { let s = S { a: [1, 2, 3] }; let v: [i32; 3] = s.a; return v[2] as i64; }
"#;
    let needle = &["lower::fixed_struct_array_cell"];
    assert_refused("narrow_array_field_i32", wide, &[], needle);
}

#[test]
fn a_public_function_keeps_four_byte_elements() {
    let source = "pub fn keep(p: [i32; 3], q: [u32; 3]) -> [i32; 3] { p }\n";
    let module = parser::parse(source).expect("parse");
    let ir = lower_to_ir(&module).expect("lower");
    let text = lower_ir_to_mlir(&ir).expect("mlir").text;
    let header = text.lines().find(|l| l.contains("func.func @keep("));
    let header = header.expect("the function");
    assert_eq!(header.matches("tensor<3xi32>").count(), 3, "{header}");
}
