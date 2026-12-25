// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match`, its patterns and the constructions of a variant are checked at every place.
//!
//! Each refused program ran no arm, ran the wrong one, or made a value with a wrong part, without
//! a message. Each accepted program stands next to a rule: it has the same shape and is right.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test match_checks`

mod common;
use common::legs;

use libmind::parser::parse_with_diagnostics;

const DECLS: &str = "enum C { Red, Green, Blue }\n\
    enum D { P, Q }\n\
    enum E { V(i64, i64), W }\n\
    enum S { Rect { w: i64, h: i64 }, Dot { r: i64 } }\n\
    struct R { x: i64, y: i64 }\n\
    const KA: i64 = 4;\n";

fn program(body: &str) -> String {
    format!("{DECLS}{body}\n")
}

/// `while` is a `std-surface` form: the low-level profile refuses a body that has one.
fn in_this_profile(body: &str) -> bool {
    cfg!(feature = "std-surface") || !body.contains("while ")
}

/// The code and a part of the message of each refused form.
#[test]
fn refused_forms_name_the_rule() {
    let rows: [(&str, &str, &str); 18] = [
        // A variant without an open arm, where the type checker does not look.
        (
            "fn f(c: C) -> i64 { let mut r = 7; while r > 6 { r = match c { C::Red => 1, C::Green => 2 }; } r }",
            "match::non_exhaustive",
            "`C::Blue`",
        ),
        (
            "module m {\n    enum F { A, B }\n    pub fn g(f: F) -> i64 { match f { F::A => 1 } }\n}",
            "match::non_exhaustive",
            "::B`",
        ),
        (
            "fn f(s: S) -> i64 { match s { S::Rect { w } => w } }",
            "match::non_exhaustive",
            "`S::Dot`",
        ),
        (
            "fn f(o: Option<i64>) -> i64 { let r = match o { Some(v) => v, }; r }",
            "match::non_exhaustive",
            "`Option::None`",
        ),
        (
            "fn f(o: Option<i64>) -> i64 { match o { Some(v) if v > 9 => 1, None => 2, } }",
            "match::non_exhaustive",
            "`Option::Some`",
        ),
        // The variants of another enum.
        (
            "fn f(c: C) -> i64 { match c { D::P => 1, D::Q => 2 } }",
            "E2008",
            "name the variants of `C`",
        ),
        (
            "fn f(c: C) -> i64 { match c { C::Red => 1, D::Q => 2, _ => 3 } }",
            "E2008",
            "of `C` and of `D`",
        ),
        // The shape of a pattern.
        (
            "fn f(e: E) -> i64 { match e { E::V(a) => a, E::W => 5 } }",
            "E2001",
            "write `E::V(v1, v2)`",
        ),
        (
            "fn f(s: S) -> i64 { match s { S::Rect { z } => z, _ => 0 } }",
            "E2008",
            "no field `z`",
        ),
        (
            "fn f(c: C) -> i64 { match c { C::Pink => 1, _ => 0 } }",
            "E2008",
            "unknown variant `Pink`",
        ),
        // A bare name binds every value.
        (
            "fn f(c: C, k: i64) -> i64 { match c { Red if k > 0 => 1, _ => 2 } }",
            "E2301",
            "write `C::Red`",
        ),
        (
            "fn f(x: i64) -> i64 { match x { KA => 1, _ => 2 } }",
            "E2301",
            "x if x == KA",
        ),
        (
            "fn f(o: Option<i64>) -> i64 { match o { Some(None) => 1, _ => 2 } }",
            "E2301",
            "`None` inside a pattern",
        ),
        (
            "fn f(c: C) -> i64 { match c { C::Red => 1, Blue => 3 } }",
            "match::non_exhaustive",
            "`C::Green`",
        ),
        // Constructions.
        (
            "fn f() -> i64 { let e = E.V(1); 0 }",
            "E2007",
            "2 value(s), 1 given",
        ),
        (
            "fn f() -> i64 { let s = S.Rect { w: 6 }; 0 }",
            "E2005",
            "misses the field(s) h",
        ),
        (
            "fn f() -> i64 { let s = S::Rect { w: 6, h: 1, w: 2 }; 0 }",
            "E2005",
            "`w` twice",
        ),
        (
            "fn f() -> i64 { let w = 3; let h = 4; let s = S::Rect { w, h }; 0 }",
            "E2005",
            "named fields",
        ),
    ];
    for (body, code, needle) in rows.into_iter().filter(|row| in_this_profile(row.0)) {
        let refused = parse_with_diagnostics(&program(body)).err();
        let refused = refused.unwrap_or_else(|| panic!("accepted: {body}"));
        assert_eq!(refused[0].code, code, "{body}: {}", refused[0].message);
        assert!(
            refused[0].message.contains(needle),
            "{body}: {}",
            refused[0].message
        );
    }
}

/// A variant name of two enums is left to the type check, which reports it. With one enum the
/// same name is the variant.
#[test]
fn a_variant_name_of_two_enums_is_reported_by_the_check() {
    let two = program("enum F { V(i64), U }\nfn f() -> i64 { let e = V(7); 0 }");
    let (status, text) = legs::check("match_checks", "two_enums", &two);
    assert_eq!(status, 1, "{text}");
    assert!(text.contains("E2002") && text.contains("E::V"), "{text}");
    let one = "enum F { V(i64), U }\n\
               fn main() -> i64 { let e = V(7); match e { F::V(x) => x, F::U => 0 } }\n";
    let (status, text) = legs::check("match_checks", "one_enum", one);
    assert_eq!(status, 0, "{text}");
    if let Some(status) = legs::mlir_exit("match_checks", "one_enum_run", one) {
        assert_eq!(status, 7);
    }
}

/// Right programs next to each rule. Each parses; the value is pinned where the MLIR build runs.
#[test]
fn right_forms_keep_their_value() {
    let rows: [(&str, i32, &str); 11] = [
        (
            "wildcard",
            3,
            "fn f(c: C) -> i64 { match c { C::Red => 1, _ => 3 } }\nfn main() -> i64 { f(C::Blue) }",
        ),
        (
            "all_in_loop",
            3,
            "fn main() -> i64 { let mut r = 0; let mut i = 0; while i < 1 { r = match C::Blue { C::Red => 1, C::Green => 2, C::Blue => 3 }; i = i + 1; } r }",
        ),
        (
            "guard_then_open",
            2,
            "fn f(c: C, k: i64) -> i64 { match c { C::Red if k > 0 => 1, C::Red => 2, _ => 3 } }\nfn main() -> i64 { f(C::Red, 0) }",
        ),
        (
            "last_bare_takes_what_is_left",
            3,
            "fn main() -> i64 { match C::Blue { C::Red => 1, C::Green => 2, Blue => 3 } }",
        ),
        (
            "binding_is_no_variant",
            7,
            "fn main() -> i64 { match 7 { 1 => 1, other => other } }",
        ),
        (
            "guarded_none",
            7,
            "fn main() -> i64 { let o: Option<i64> = Some(7); match o { None if 1 > 0 => 1, Some(v) => v, _ => 9, } }",
        ),
        (
            "guarded_none_of_none",
            1,
            "fn main() -> i64 { let o: Option<i64> = None; match o { None if 1 > 0 => 1, Some(v) => v, _ => 9, } }",
        ),
        (
            "constant_by_guard",
            13,
            "fn f(c: i64) -> i64 { match c { x if x == KA => 1, _ => 3 } }\nfn main() -> i64 { f(4) * 10 + f(5) }",
        ),
        (
            "constant_name_in_a_variant_binds",
            6,
            "fn f(e: E) -> i64 { match e { E::V(KA, b) => b, E::W => 2 + KA } }\nfn main() -> i64 { f(E::W) }",
        ),
        (
            "parts_and_fields",
            46,
            "fn main() -> i64 { let a = match E.V(3, 4) { E::V(x, y) => x * 10 + y, E::W => 0 }; let b = match S.Rect { h: 8, w: 4 } { S::Rect { w, h } => w * h, S::Dot { r } => r }; a + b - 20 }",
        ),
        (
            "closure_with_the_name_of_a_variant",
            6,
            "fn main() -> i64 { let n: i64 = 5; let Red = |n; x: i64| -> i64 { x + n }; let r = Red(1); r }",
        ),
    ];
    for (case, value, body) in rows.into_iter().filter(|row| in_this_profile(row.2)) {
        let source = program(body);
        if let Err(refused) = parse_with_diagnostics(&source) {
            panic!("{case}: {}", refused[0].message);
        }
        // The value of an enum path does not lower in the low-level profile.
        let built =
            cfg!(feature = "std-surface").then(|| legs::mlir_exit("match_checks", case, &source));
        if let Some(status) = built.flatten() {
            assert_eq!(status, value, "{case}");
        }
    }
}

/// An enum that this file cannot see is not judged, and the type checker keeps its own shape.
#[test]
fn what_the_pass_does_not_judge() {
    let imported = "import lib.shapes;\nfn f(k: Kind) -> i64 { match k { Kind::A => 1 } }\n\
                    fn g() -> i64 { V(1, 2) }\n";
    assert!(parse_with_diagnostics(imported).is_ok());
    // A function with the name of a variant: the call is not judged here.
    let named = program("fn V(x: i64) -> i64 { x + 1 }\nfn main() -> i64 { V(7, 1) }");
    assert!(parse_with_diagnostics(&named).is_ok());
    let checker = program("fn f(c: C) -> i64 {\n    match c { C::Red => 1, C::Green => 2 }\n}");
    assert!(parse_with_diagnostics(&checker).is_ok());
    // The pattern of a struct, also beside a variant of its name.
    for body in [
        "fn f(p: R) -> i64 { match p { R { x, y } => y * 10 + x, _ => 99 } }",
        "enum F { R { z: i64 }, T }\nfn f(p: R) -> i64 { match p { R { x, y } => y * 10 + x } }",
    ] {
        assert!(parse_with_diagnostics(&program(body)).is_ok(), "{body}");
    }
    let rebound = program("fn f(c: C) -> i64 { let c = D::P; match c { D::P => 1, D::Q => 2 } }");
    assert!(parse_with_diagnostics(&rebound).is_ok());
}
