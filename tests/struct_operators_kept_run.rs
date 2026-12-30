// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a record keeps beside `tests/struct_operators_run.rs`: for `==`, `!=`, `+` and `-` with an
//! integer and under `!` it is its address (the end of a list, the address of a field), two arrays
//! of literals work element by element, and a name of another module or of the standard library does
//! not decide the type.
//! `BigInt` and `Rat` take no operator.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test struct_operators_kept_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_build, assert_refused, assert_wrong_program};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const DECLS: &str = "struct P { x: i64, y: i64 }\n\
    fn mk(x: i64) -> P { return P { x: x, y: 2 }; }\n";

/// The errors of `mindc check`, one line each.
fn errors(stem: &str, source: &str) -> Vec<String> {
    let dir = scratch_dir("struct_operators_kept").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), source).expect("source");
    let out = Command::new(require_mindc())
        .args(["check", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let text = [out.stdout, out.stderr].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    text.lines()
        .filter(|line| line.starts_with("main.mind:") && !line.contains("fmt::drift"))
        .map(str::to_string)
        .collect()
}

fn run(stem: &str, body: &str, modules: Modules, expected: i64) {
    let main = format!("use lib_a;\nuse lib_b;\n{DECLS}fn score() -> i64 {{ {body} }}");
    assert_build(stem, &main, modules, expected);
}

#[test]
fn beside_an_integer_a_record_is_its_address() {
    let check = |stem: &str, expr: &str| {
        let source = format!("{DECLS}fn f(p: P) -> i64 {{\n    let r = {expr};\n}}\n");
        let found = errors(stem, &source);
        found.iter().filter(|e| e.contains("E2005")).count()
    };
    for (at, expr) in [
        "p == 8", "8 == p", "p != 8", "8 != p", "p + 8", "8 + p", "p - 8",
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(check(&format!("beside_{at}"), expr), 0, "{expr}");
    }
    // The value of each other operator is made of the bits of the address: another one in each run.
    // Only the order beside 0 asks for the null.
    for (at, op) in [
        "*", "/", "%", "<", "<=", ">", ">=", "&", "|", "^", "<<", ">>",
    ]
    .iter()
    .enumerate()
    {
        for (side, expr) in [format!("p {op} 8"), format!("8 {op} p")]
            .iter()
            .enumerate()
        {
            assert_eq!(check(&format!("bits_{at}_{side}"), expr), 1, "{expr}");
        }
    }
    let lib = "pub struct L { k: i64 }\n";
    let modules: Modules = &[("lib_a", lib), ("lib_b", lib)];
    run(
        "null_test",
        "let p = mk(1); if p == 0 { return 1; } if !p { return 2; } if 0 < p { return 3; } 0",
        modules,
        3,
    );
    run(
        "null_order",
        "let p = mk(1); if p <= 0 { return 1; } if 0 < p { return 3; } 0",
        modules,
        3,
    );
    run(
        "field_address",
        "let p = mk(7); return __mind_load_i64(p + 8) * 100 + ((p + 8) - p);",
        modules,
        208,
    );
    let list = "struct N { v: i64, next: i64 }\n\
        fn sum(n: N) -> i64 { let mut c: N = n; let mut s: i64 = 0; \
        while c != 0 { s = s + c.v; c = c.next; } return s; }\n\
        fn score() -> i64 { let a = N { v: 1, next: 0 }; let b = N { v: 2, next: a as i64 }; \
        return sum(b); }";
    assert_build("list_end", list, &[], 3);
    // Another number than 0 can end the list, and an integer can hold the address.
    let marked = "struct N { v: i64, next: i64 }\n\
        fn sum(n: N) -> i64 { let mut c: N = n; let mut s: i64 = 0; \
        while c != -1 { s = s + c.v; c = c.next; } return s; }\n\
        fn score() -> i64 { let a = N { v: 1, next: 0 - 1 }; let b = N { v: 2, next: a as i64 }; \
        let h: i64 = b as i64; if b == h { return sum(b); } return 0; }";
    assert_build("list_marked", marked, &[], 3);
}

#[test]
fn two_arrays_keep_their_element_operators() {
    for (at, op) in ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"]
        .iter()
        .enumerate()
    {
        let source = format!(
            "fn f() -> i64 {{\n    let a: [i64; 2] = [9, 8];\n    let b: [i64; 2] = [1, 2];\n    \
             let r = a {op} b;\n    return 0;\n}}\n"
        );
        let found = errors(&format!("elements_{at}"), &source);
        assert!(found.is_empty(), "{op}: {found:?}");
        // Two parameters are addresses, and the build of the operator failed.
        let source = format!(
            "fn f(a: [i64; 2], b: [i64; 2]) -> i64 {{\n    let r = a {op} b;\n    return 0;\n}}\n"
        );
        let found = errors(&format!("elements_param_{at}"), &source);
        assert_eq!(found.len(), 1, "{op}: {found:?}");
        assert!(found[0].contains("E2005"), "{op}: {found:?}");
    }
    for (at, op) in ["==", "!=", "<", "<=", ">", ">="].iter().enumerate() {
        let source = format!(
            "fn f(a: [i64; 2], b: [i64; 2]) -> i64 {{\n    let r = a {op} b;\n    return 0;\n}}\n"
        );
        let found = errors(&format!("elements_refused_{at}"), &source);
        assert_eq!(found.len(), 1, "{op}: {found:?}");
        assert!(found[0].contains("E2005"), "{op}: {found:?}");
    }
    let sum = "fn score() -> i64 { let a: [i64; 2] = [1, 2]; let b: [i64; 2] = [10, 20]; \
        let c = a + b; return c[0] + c[1]; }";
    assert_build("array_sum", sum, &[], 33);
}

/// Two records that are one record: the message names the way, and the way gives the value.
#[test]
fn the_message_names_the_way_for_the_same_record() {
    for (op, stem) in [("==", "same_eq"), ("!=", "same_ne")] {
        for (form, make) in [
            ("struct", "mk(1)"),
            ("array", "[1, 2]"),
            ("vec", "vec_new()"),
        ] {
            let source = format!(
                "{DECLS}fn f() -> i64 {{\n    let a = {make};\n    let b = a;\n    \
                 let r = a {op} b;\n    return 0;\n}}\n"
            );
            let found = errors(&format!("{stem}_{form}"), &source);
            // An array has no such way: a cast of it does not build.
            let way = match form {
                "array" => "compare the elements in a loop".to_string(),
                _ => format!("`a as i64 {op} b as i64`"),
            };
            assert_eq!(found.len(), 1, "{form}: {found:?}");
            assert!(found[0].contains(&way), "{form}: {found:?}");
        }
    }
    let elements = "fn score() -> i64 { let a = [1, 2]; let b = a; \
        if a[0] == b[0] && a[1] == b[1] { return 1; } return 0; }";
    assert_build("array_by_elements", elements, &[], 1);
    // A tuple and an `Option` compare by their parts.
    for (stem, make) in [("parts_tuple", "(1, 2)"), ("parts_option", "Some(4)")] {
        let source = format!(
            "fn score() -> i64 {{ let a = {make}; let b = {make}; if a == b {{ return 1; }} \
             return 0; }}"
        );
        assert_build(stem, &source, &[], 1);
    }
    let same = "fn score() -> i64 { let p = mk(1); let t = (1, 2); let o = Some(4); \
        let a: array<i64> = [1, 2]; if p as i64 == p as i64 && t as i64 == t as i64 && \
        o as i64 == o as i64 && a as i64 == a as i64 && p as i64 != mk(1) as i64 \
        { return 1; } return 0; }";
    assert_build("same_record", &format!("{DECLS}{same}"), &[], 1);
}

#[test]
fn an_exact_number_takes_no_operator() {
    for (module, ty, make) in [
        ("std.bignum", "BigInt", "big_from_i64(3)"),
        ("std.rational", "Rat", "rat_from_i64(3)"),
    ] {
        for (at, expr) in [
            "a == b", "a == 0", "a > 2", "a + 1", "1 + a", "a + b", "!a", "-a", "~a",
        ]
        .iter()
        .enumerate()
        {
            for (bound, head) in [
                ("param", format!("fn f(a: {ty}, b: {ty}) -> i64 {{\n")),
                (
                    "local",
                    format!("fn f() -> i64 {{\n    let a = {make};\n    let b = {make};\n"),
                ),
            ] {
                let source =
                    format!("import {module};\n{head}    let r = {expr};\n    return 0;\n}}\n");
                let found = errors(&format!("exact_{ty}_{bound}_{at}"), &source);
                assert_eq!(found.len(), 1, "{ty} {bound} {expr}: {found:?}");
                assert!(found[0].contains("E2005"), "{expr}: {found:?}");
                assert!(found[0].contains(&format!("`{module}.{ty}`")), "{found:?}");
                assert!(!found[0].contains("as i64"), "{found:?}");
            }
        }
    }
    // A compound store does not make the number unknown.
    let store = "import std.bignum;\nfn f() -> i64 {\n    let mut a = big_from_i64(3);\n    \
        a += 1;\n    return 0;\n}\n";
    assert_eq!(errors("exact_store", store).len(), 1);
    // No number is made of its address.
    for (stem, code, line) in [
        ("exact_place", "E2001", "let n: i64 = a;"),
        ("exact_cast", "E2016", "let n = a as i64;"),
    ] {
        let source = format!(
            "import std.bignum;\nfn f() -> i64 {{\n    let a = big_from_i64(3);\n    {line}\n    \
             return 0;\n}}\n"
        );
        let found = errors(stem, &source);
        assert_eq!(found.len(), 1, "{stem}: {found:?}");
        assert!(found[0].contains(code), "{stem}: {found:?}");
    }
    // A struct of the program with the same short name is a record like any other.
    let own =
        "struct Rat { n: i64 }\nfn f(a: Rat) -> i64 {\n    let r = a == 0;\n    return 0;\n}\n";
    assert!(errors("own_rat", own).is_empty());
}

/// An enum without values keeps `==` beside another enum of its name that has a value, and the
/// one with a value is refused there.
#[test]
fn another_enum_of_the_same_name_does_not_decide() {
    let a = "pub enum K { A, B }\npub fn first() -> K { return K::A; }\n";
    let b = "pub enum K { A, C(i64) }\npub fn mk() -> K { return K::C(4); }\n";
    let modules: Modules = &[("lib_a", a), ("lib_b", b)];
    run(
        "enum_call",
        "if lib_a.first() == lib_a.K::A { return 1; } return 0;",
        modules,
        1,
    );
    run(
        "enum_local",
        "let k = lib_a.first(); if k != lib_a.K::B { return 1; } return 0;",
        modules,
        1,
    );
    // Called without its module, the result has the bare name `K`: not each `K` holds a value.
    run(
        "enum_bare",
        "if first() == first() { return 1; } return 0;",
        modules,
        1,
    );
    let main = "use lib_a;\nuse lib_b;\nfn score() -> i64 { \
        if lib_b.K::C(4) == lib_b.K::C(4) { return 1; } return 0; }";
    assert_wrong_program("enum_boxed", main, modules, "E2005");
}

/// A function of the program with the name of a function of the standard library gives what the
/// program declares; the function of the standard library still gives its record.
#[test]
fn a_project_function_with_a_std_name_gives_its_own_type() {
    let a = "pub fn vec_push(a: i64, b: i64) -> i64 { return 99; }\n";
    let modules: Modules = &[
        ("lib_a", a),
        ("lib_b", "pub fn one() -> i64 { return 1; }\n"),
    ];
    run(
        "own_vec_push",
        "if lib_a.vec_push(1, 2) == lib_a.vec_push(1, 2) { return lib_a.vec_push(1, 2) + 1; } 0",
        modules,
        100,
    );
    let source = "fn f(a: Vec<i64>) -> i64 {\n    let r = vec_push(a, 1) == vec_push(a, 1);\n    \
        return 0;\n}\n";
    let found = errors("std_vec_push", source);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("E2005"), "{found:?}");
}

/// The rule is about operators. To `print` and to a store, a value of an enum with a value in a
/// variant stays the number it was: a variable that holds it and then an integer keeps both.
#[test]
fn an_enum_value_stays_a_number_to_print_and_to_a_store() {
    let head = "enum E { A, B(i64) }\nstruct S { e: E }\nfn z() -> E { return 0; }\n\
        fn show(t: i64) -> i64 { print(t); return t; }\n";
    for (stem, body) in [
        (
            "assigned",
            "let mut e = E::A; e = 0; print(e); if e == 0 { return 1; } return 0;",
        ),
        (
            "if_value",
            "let v = if 0 == 1 { E::B(1) } else { 0 }; print(v); return 1;",
        ),
        (
            "match_value",
            "let v = match 0 { 1 => E::B(1), _ => 0 }; print(v); return 1;",
        ),
        ("parameter", "let mut e = E::A; e = 0; return show(e) + 1;"),
    ] {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_build(&format!("enum_number_{stem}"), &main, &[], 1);
    }
    // The operator calculates with the address of the value itself, and so does a `print` on a way
    // that the source does not show to be the number: another number in each run.
    for (stem, body, needle) in [
        ("bit_store", "let mut c = E::A; c &= 0; return 1;", "E2005"),
        (
            "enum_way",
            "let v = if 1 == 1 { E::B(1) } else { 0 }; print(v); return 1;",
            "lower.print_operand",
        ),
        (
            "enum_again",
            "let mut e = E::A; e = 0; e = E::B(3); print(e); return 1;",
            "lower.print_operand",
        ),
        (
            "unknown_way",
            "let n = [1, 2]; let mut e = E::B(2); if n[0] == 2 { e = 0; } print(e); return 1;",
            "lower.print_operand",
        ),
    ] {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_refused(&format!("enum_address_{stem}"), &main, &[], &[needle]);
    }
    // `print` of a value of an enum with a payload is refused by name where the value comes from a
    // call, a field or an element.
    for (stem, body) in [
        ("returned", "let x = z(); print(x); return 1;"),
        ("field", "let s = S { e: 0 }; print(s.e); return 1;"),
        ("element", "let a: array<E> = [z()]; print(a[0]); return 1;"),
    ] {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        let named = "`print` of an enum value with a payload";
        let needles = ["lower.print_operand", named];
        assert_refused(&format!("enum_print_{stem}"), &main, &[], &needles);
    }
    // `==` and `+=` on such a value would take the address of its record: they are refused.
    for (stem, body) in [
        (
            "assigned_enum",
            "let mut c = E::B(4);\n    c = E::B(5);\n    let r = c == E::B(5);",
        ),
        ("sum_store", "let mut c = z();\n    c += 1;"),
    ] {
        let source = format!("{head}fn f() -> i64 {{\n    {body}\n    return 0;\n}}\n");
        let found = errors(&format!("enum_{stem}"), &source);
        assert_eq!(found.len(), 1, "{stem}: {found:?}");
        assert!(found[0].contains("E2005"), "{stem}: {found:?}");
    }
}
