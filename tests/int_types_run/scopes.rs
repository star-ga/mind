// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a name follows its scope and its module. A submodule of `int_types_run`.

use super::{DECLS, both};
use crate::common::project_parity::assert_both;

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
