// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The signedness and the width of an integer operand hold in every form, in the MLIR
//! executable and in `mindc test`.
//!
//! Before, a `u64` struct field, constant, array element or payload compared signed, and the
//! result of an imported `u8` function did not wrap: `(lib_a.gu8() + 11) / 2` gave 133. The rule
//! (determinism.md, section 1): "An 8- or 16-bit arithmetic intermediate (`+ - * / %` and
//! shifts) is re-wrapped to the widest 8- or 16-bit operand width; an operand that is a wider
//! variable, or a cast to a wider type, leaves it unwrapped." The native back end refuses these
//! types by name (a key of `lane.`); the last test pins that.
//!
//! Each score is 1 or 0: an exit status has 8 bits and hides a wrong high part.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test int_types_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_native_refused};

const DECLS: &str = "struct S { a: u64, b: i64, n: u8 }\n\
    fn mk() -> S { return S { a: 0 - 1, b: 0 - 1, n: 255 }; }\n\
    struct O { k: i64, s: S }\nstruct Q { v: array<u64> }\nstruct H { o: Option<u64> }\n\
    enum E { A(u64), B }\n\
    const K: u64 = 0 - 1;\nconst L: u64 = K / 2;\nconst T: [u64; 2] = [0 - 1, 3];\n\
    const N: u8 = 255;\nconst C = 1000;\nconst W: [u8; 2] = [255, 3];\n\
    fn mo(x: i64) -> Option<u64> { if x > 0 { return Some(0 - 1); } return None; }\n\
    fn mn(x: i64) -> Option<u8> { if x > 0 { return Some(255); } return None; }\n\
    fn er(x: i64) -> Result<i64, u64> { if x > 0 { return Err(0 - 1); } return Ok(1); }\n\
    fn xs() -> array<u64> { return [0 - 1, 3]; }\nfn gu8() -> u8 { return 255; }\n\
    fn s_top(s: S) -> u64 { return s.a; }\nfn wide() -> i64 { return 1000; }\n\
    fn id<T>(x: T) -> T { return x; }\n\
    fn big<T>(x: T) -> i64 { if x > 5 { return 1; } return 0; }\n";

fn both(rows: &[(&str, &str, &str)]) {
    for (name, before, condition) in rows {
        let main = format!(
            "{DECLS}fn score() -> i64 {{ {before} if {condition} {{ return 1; }} return 0; }}"
        );
        assert_both(name, &main, &[], 1);
    }
}

#[test]
fn a_u64_field_is_unsigned_in_every_sensitive_operation() {
    both(&[
        ("field_gt", "let s = mk();", "s.a > 5"),
        ("field_call", "", "mk().a > 5"),
        ("field_nested", "let o = O { k: 1, s: mk() };", "o.s.a > 5"),
        (
            "field_div",
            "let s = mk();",
            "s.a / 2 == 9223372036854775807",
        ),
        ("field_rem", "let s = mk();", "s.a % 10 == 5"),
        ("field_shr", "let s = mk();", "s.a >> 60 == 15"),
        ("field_float", "let s = mk();", "(s.a as f64) > 1.0"),
        ("field_sum", "let s = mk();", "(s.a - 1) > 5"),
        ("field_let", "let s = mk(); let q = s.a;", "q > 5"),
        ("field_and", "let s = mk();", "s.b < 0 && s.a > 5"),
        (
            "field_element",
            "let a: array<S> = [mk(), mk()];",
            "a[0].a > 5",
        ),
        ("field_method", "let s = mk();", "s.top() > 5"),
        ("field_signed", "let s = mk();", "s.b < 5"),
        ("field_as_i64", "let s = mk();", "(s.a as i64) < 5"),
        (
            "field_loop",
            "let s = mk(); let mut m = s.a; let mut i: i64 = 0; while i < 2 { m = m / 2; i = i + 1; }",
            "m == 4611686018427387903",
        ),
        (
            "field_sum_loop",
            "let s = mk(); let mut m = 0; let mut i: i64 = 0; while i < 1 { m = m + s.a; i = i + 1; }",
            "m > 5",
        ),
    ]);
}

#[test]
fn a_u64_constant_element_or_payload_is_unsigned() {
    both(&[
        ("const_gt", "", "K > 5"),
        ("const_sum", "", "K - 2 > 5"),
        ("const_of_const", "", "L == 9223372036854775807"),
        ("const_float", "", "(K as f64) > 1.0"),
        ("const_array", "", "T[0] > 5"),
        ("fixed_array", "let a: [u64; 2] = [0 - 1, 3];", "a[0] > 5"),
        ("array", "let a: array<u64> = [0 - 1, 3];", "a[0] > 5"),
        ("array_call", "", "xs()[0] > 5"),
        ("array_field", "let q = Q { v: [0 - 1, 3] };", "q.v[0] > 5"),
        (
            "array_each",
            "let a: array<u64> = [0 - 1, 3]; let mut n: i64 = 0; for x in a { if x > 5 { n = n + 1; } }",
            "n == 1",
        ),
        (
            "payload_let",
            "let o = mo(1); let r = match o { Some(v) => v > 5, None => false, };",
            "r",
        ),
        (
            "payload_call",
            "let r = match mo(1) { Some(v) => v > 5, None => false, };",
            "r",
        ),
        (
            "payload_field",
            "let h = H { o: Some(0 - 1) }; let r = match h.o { Some(v) => v > 5, None => false, };",
            "r",
        ),
        (
            "payload_error",
            "let r = match er(1) { Err(e) => e > 5, Ok(v) => false, };",
            "r",
        ),
        (
            "payload_enum",
            "let e = E::A(0 - 1); let r = match e { E::A(v) => v > 5, E::B => false, };",
            "r",
        ),
        ("unwrap", "", "mo(1).unwrap() > 5"),
        ("unwrap_or", "", "mo(0).unwrap_or(K) > 5"),
    ]);
}

#[test]
fn a_u64_value_of_a_branch_or_a_generic_call_is_unsigned() {
    both(&[
        (
            "if_value",
            "let u: u64 = 0 - 1; let q = if u == 0 { 1 } else { u };",
            "q > 5",
        ),
        (
            "if_field",
            "let s = mk(); let q = if s.b < 0 { s.a } else { 1 };",
            "q > 5",
        ),
        (
            "match_value",
            "let u: u64 = 0 - 1; let z: i64 = 1; let q = match z { 1 => u, _ => 2, };",
            "q > 5",
        ),
        (
            "block_value",
            "let u: u64 = 0 - 1; let q = { let w: i64 = 1; u };",
            "q > 5",
        ),
        ("generic", "let u: u64 = 0 - 1;", "id(u) > 5"),
        ("generic_body", "let u: u64 = 0 - 1;", "big(u) == 1"),
        (
            "generic_narrow",
            "let u: u8 = 255;",
            "(id(u) + 11) / 2 == 5",
        ),
        ("complement", "let u: u64 = 0;", "(~u) >> 60 == 15"),
        (
            "signed_shift",
            "let a: i64 = 0 - 8; let c: u64 = 1;",
            "a >> c == 0 - 4",
        ),
    ]);
}

#[test]
fn a_u64_part_of_a_tuple_is_unsigned() {
    for (name, before) in [
        ("tuple_field", "let s = mk(); let (a, b) = (s.a, 3);"),
        ("tuple_call", "let (a, b) = pair();"),
    ] {
        let main = format!(
            "{DECLS}fn pair() -> (u64, i64) {{ return (0 - 1, 3); }}\n\
             fn score() -> i64 {{ {before} if a > 5 {{ return 1; }} return 0; }}"
        );
        assert_both(name, &main, &[], 1);
    }
}

#[test]
fn a_narrow_result_wraps_in_every_form() {
    both(&[
        ("narrow_const", "", "(N + 11) / 2 == 5"),
        ("narrow_const_array", "", "(W[0] + 11) / 2 == 5"),
        (
            "narrow_array",
            "let a: [u8; 2] = [255, 3];",
            "(a[0] + 11) / 2 == 5",
        ),
        (
            "narrow_dynamic",
            "let a: array<u8> = [255, 3];",
            "(a[0] + 11) / 2 == 5",
        ),
        (
            "narrow_let",
            "let u: u8 = 255; let q = u;",
            "(q + 11) / 2 == 5",
        ),
        ("narrow_let_call", "let q = gu8();", "(q + 11) / 2 == 5"),
        (
            "narrow_let_field",
            "let s = mk(); let q = s.n;",
            "(q + 11) / 2 == 5",
        ),
        (
            "narrow_payload",
            "let r = match mn(1) { Some(v) => (v + 11) / 2, None => 9, };",
            "r == 5",
        ),
        ("narrow_unwrap", "", "(mn(1).unwrap() + 11) / 2 == 5"),
        (
            "narrow_if",
            "let u: u8 = 255; let z: i64 = 1;",
            "((if z > 0 { u } else { 1 }) + 11) / 2 == 5",
        ),
        ("narrow_group", "let u: u8 = 255;", "(u + (5 + 6)) / 2 == 5"),
        (
            "narrow_xor",
            "let a: u8 = 240; let b: u8 = 15;",
            "((a ^ b) + 11) / 2 == 5",
        ),
        ("narrow_not", "let a: u8 = 0;", "~a == 255"),
    ]);
}

#[test]
fn a_wider_operand_of_any_form_leaves_the_result_unwrapped() {
    let u = "let u: u8 = 1; let s = S { a: 1, b: 1000, n: 1 }; let a: [i64; 2] = [1000, 2];";
    both(&[
        ("wide_field", u, "s.b + s.n == 1001"),
        ("wide_field_variable", u, "s.b + u == 1001"),
        ("wide_call", u, "wide() + u == 1001"),
        ("wide_element", u, "a[0] + u == 1001"),
        ("wide_if", u, "(if u == 1 { a[0] } else { 1 }) + u == 1001"),
        ("wide_constant", u, "u + C == 1001"),
        (
            "wide_variable",
            "let w: i64 = 11;",
            "(gu8() + w) / 2 == 133",
        ),
    ]);
}

/// The result of an imported function, qualified and by its bare name.
#[test]
fn an_imported_result_keeps_its_type() {
    let lib = "pub struct P { a: u64, n: u8 }\npub fn mk() -> P { return P { a: 0 - 1, n: 255 }; }\n\
        pub fn gu8() -> u8 { return 255; }\npub fn gi8() -> i8 { return 127; }\n\
        pub fn gu16() -> u16 { return 65535; }\npub fn gu64() -> u64 { return 0 - 1; }\n\
        pub const K: u64 = 0 - 1;\npub const N: u8 = 255;";
    for (name, condition) in [
        ("qualified", "(lib_a.gu8() + 11) / 2 == 5"),
        ("bare", "(gu8() + 11) / 2 == 5"),
        ("signed", "(lib_a.gi8() + 1) / 2 == 0 - 64"),
        ("sixteen", "(lib_a.gu16() + 11) / 2 == 5"),
        ("widest", "(lib_a.gu16() + lib_a.gu8()) / 2 == 127"),
        ("shift", "(lib_a.gu8() << 1) / 2 == 127"),
        ("unsigned", "lib_a.gu64() > 5"),
        ("field", "lib_a.mk().a > 5"),
        ("narrow_field", "(lib_a.mk().n + 11) / 2 == 5"),
        ("constant", "lib_a.K > 5"),
        ("narrow_constant", "(lib_a.N + 11) / 2 == 5"),
    ] {
        let main = format!(
            "import lib_a;\nfn score() -> i64 {{ let z: i64 = 1; if z > 0 {{ if {condition} \
             {{ return 1; }} }} return 0; }}"
        );
        assert_both(&format!("import_{name}"), &main, &[("lib_a", lib)], 1);
    }
}

/// Two modules declare a struct of one name: a field has the type of the module that owns it.
#[test]
fn a_field_has_the_type_of_the_struct_of_its_owner() {
    let one = "pub struct A { x: u64, y: i64 }\npub fn mk() -> A { return A { x: 0 - 1, y: 5 }; }";
    let two = "pub struct A { y: i64, x: i64 }\npub fn mk2() -> A { return A { y: 7, x: 0 - 1 }; }";
    let main = "import lib_a;\nimport lib_b;\nfn score() -> i64 {\n    let p = lib_a.mk();\n    \
        let q = lib_b.mk2();\n    let mut n: i64 = 0;\n    if p.x > 5 { n = n + 1; }\n    \
        if q.x < 5 { n = n + 2; }\n    return n;\n}";
    assert_both("owners", main, &[("lib_a", one), ("lib_b", two)], 3);
}

#[test]
fn the_native_back_end_refuses_these_types_by_name() {
    let field = "struct S { a: u64 }\nfn score() -> i64 { let s = S { a: 1 }; \
        if s.a > 5 { return 1; } return 0; }";
    assert_native_refused("native_field", field, "lane.source.top_level");
    let constant = "const K: u64 = 9;\nfn score() -> i64 { if K > 5 { return 1; } return 0; }";
    assert_native_refused("native_const", constant, "lane.type.int_width");
    let narrow = "fn g() -> u8 { return 255; }\nfn score() -> i64 { return (g() + 11) / 2; }";
    assert_native_refused("native_narrow", narrow, "lane.type.int_width");
}

/// The type of a name follows its scope: a loop variable, a pattern or a region binding that has
/// the name of a `u64` is not one, and the `u64` is itself again after it.
#[test]
fn a_shadow_ends_with_its_scope() {
    let main = |body: &str| format!("enum E {{ P(i64), Q }}\nfn score() -> i64 {{ {body} }}");
    for (name, body, want) in [
        (
            "shadow_for",
            "let i: u64 = 3; let mut s: i64 = 0; for i in -2..1 { if i < 0 { s = s + 1; } } return s;",
            2,
        ),
        (
            "shadow_each",
            "let v: u64 = 3; let xs: array<i64> = [0 - 1, 2]; let mut s: i64 = 0; for v in xs { if v < 0 { s = s + 1; } } return s;",
            1,
        ),
        (
            "shadow_match",
            "let v: u64 = 3; let e = E::P(0 - 4); return match e { E::P(v) => if v < 0 { 1 } else { 0 }, E::Q => 7, };",
            1,
        ),
        (
            "shadow_region",
            "let c: i64 = 0 - 3; region { let c: u64 = 5; } if c < 0 { return 1; } return 0;",
            1,
        ),
        (
            "shadow_after",
            "let i: u64 = 0 - 1; for i in 0..2 { let q: i64 = i; } if i > 5 { return 1; } return 0;",
            1,
        ),
        (
            "signed_copy",
            "let c: u64 = 3; let d: i64 = c - 5; if d < 0 { return 1; } return 0;",
            1,
        ),
        (
            "tuple_shadow",
            "let mut r: i64 = 9; let (r, q) = (1, 2); return r;",
            1,
        ),
    ] {
        assert_both(name, &main(body), &[], want);
    }
}

/// An alias has the meaning of the module that writes it, in a result, a parameter, a field and
/// a constant.
#[test]
fn an_alias_is_read_in_its_own_module() {
    for (name, own, other, lib, condition) in [
        (
            "result",
            "u64",
            "i64",
            "pub fn g() -> W { return -1; }",
            "lib_a.g() < 0",
        ),
        (
            "result_unsigned",
            "i64",
            "u64",
            "pub fn g() -> W { return 0 - 1; }",
            "lib_a.g() > 5",
        ),
        (
            "result_narrow",
            "i64",
            "u8",
            "pub fn g() -> W { return 255; }",
            "(lib_a.g() + 11) / 2 == 5",
        ),
        (
            "param",
            "i64",
            "u64",
            "pub fn g(x: W) -> bool { return x > 5; }",
            "lib_a.g(0 - 1)",
        ),
        (
            "param_signed",
            "u64",
            "i64",
            "pub fn g(x: W) -> bool { let y: W = x; return y < 0; }",
            "lib_a.g(0 - 1)",
        ),
        (
            "field",
            "i64",
            "u64",
            "pub struct S { a: W }\npub fn g() -> S { return S { a: 0 - 1 }; }",
            "lib_a.g().a > 5",
        ),
        (
            "constant",
            "i64",
            "u64",
            "pub const K: W = 0 - 1;",
            "lib_a.K > 5",
        ),
    ] {
        let main = format!(
            "import lib_a;\ntype W = {own};\nfn score() -> i64 {{ let k: W = 1; \
             if {condition} {{ return 1; }} return 0; }}"
        );
        let lib = format!("type W = {other};\n{lib}\npub fn z() -> i64 {{ return 0; }}");
        assert_both(&format!("alias_{name}"), &main, &[("lib_a", &lib)], 1);
    }
}

/// `lib_a` hands on a struct that `lib_b` declares; `lib_c` declares one of the same name with
/// another field order. A field has the layout of the module that declares the struct.
#[test]
fn a_struct_that_a_module_hands_on_has_the_layout_of_its_declaration() {
    let lib_b = "pub struct A { x: i64, y: i64 }\npub fn make() -> A { return A { x: 1, y: 5 }; }\n\
        pub fn read(p: A) -> i64 { return p.y; }";
    let lib_c = "pub struct A { y: i64, x: i64 }\npub fn zero() -> i64 { return 0; }";
    for (name, lib_a, value) in [
        (
            "result",
            "pub fn mk() -> A { return lib_b.make(); }",
            "lib_a.mk().y",
        ),
        (
            "qualified",
            "pub fn mk() -> lib_b.A { return lib_b.make(); }",
            "lib_a.mk().y",
        ),
        (
            "field",
            "pub struct W { n: i64, a: A }\npub fn mk() -> W { return W { n: 3, a: lib_b.make() }; }",
            "lib_a.mk().a.y",
        ),
        (
            "param",
            "fn rd(p: A) -> i64 { return p.y; }\npub fn mk() -> i64 { return rd(lib_b.make()); }",
            "lib_a.mk()",
        ),
        (
            "local",
            "pub fn mk() -> i64 { let p: A = lib_b.make(); return p.y; }",
            "lib_a.mk()",
        ),
        (
            "literal",
            "pub fn mk() -> i64 { return lib_b.read(A { x: 1, y: 5 }); }",
            "lib_a.mk()",
        ),
    ] {
        let main = format!(
            "import lib_a;\nimport lib_c;\nfn score() -> i64 {{ return {value} + lib_c.zero(); }}"
        );
        let lib_a = format!("import lib_b;\n{lib_a}");
        let modules = [
            ("lib_a", lib_a.as_str()),
            ("lib_b", lib_b),
            ("lib_c", lib_c),
        ];
        assert_both(&format!("handed_{name}"), &main, &modules, 5);
    }
}
