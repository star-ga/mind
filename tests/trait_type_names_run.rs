// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type with two names is one type in a trait and its `impl`, and a `return` at the end of its
//! line in a function that gives `unit`. And the length of a text that an `i64` held.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test trait_type_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused};

fn program(declared: &str, written: &str, body: &str, call: &str) -> String {
    format!(
        "struct C {{ n: i64 }}\ntrait T {{ fn f{declared} }}\n\
         impl T for C {{ fn f{written} {{ {body} }} }}\n\
         fn score() -> i64 {{ let c = C {{ n: 1 }}; let d = C {{ n: 2 }}; {call} }}\n"
    )
}

/// Each of them was refused with E2001.
#[test]
fn another_name_of_a_type_is_the_type_of_the_trait() {
    let rows = [
        (
            "no_result",
            "(c: C)",
            "(c: C) -> ()",
            "c.n = 3;",
            "c.f(); c.n + d.n - 2",
        ),
        (
            "unit",
            "(c: C) -> unit",
            "(c: C) -> ()",
            "c.n = 3;",
            "c.f(); c.n + d.n - 2",
        ),
        (
            "size",
            "(c: C) -> usize",
            "(c: C) -> u64",
            "3",
            "c.f() as i64 + d.n - 2",
        ),
        (
            "text",
            "(c: C, s: String) -> i64",
            "(c: C, s: string) -> i64",
            "c.n + string_len(s)",
            "c.f(\"ab\") + d.n - 2",
        ),
        (
            "reference",
            "(c: C, o: C) -> i64",
            "(c: C, o: &C) -> i64",
            "c.n + o.n",
            "c.f(d)",
        ),
    ];
    for (name, declared, written, body, call) in rows {
        assert_build(
            &format!("trait_{name}"),
            &program(declared, written, body, call),
            &[],
            3,
        );
    }
}

/// `Vec` and `Map` without parts, `bytes`, and an alias of an import beside its type.
#[test]
fn a_type_of_std_or_of_an_import_with_two_names_is_one_type() {
    let c = "struct C { n: i64 }\n";
    let units = [("units", "pub type Meters = i64;\n")];
    let rows = [
        (
            "alias",
            format!(
                "use units;\n{c}trait T {{ fn f(c: C, m: Meters) -> i64 }}\n\
                 impl T for C {{ fn f(c: C, m: i64) -> i64 {{ c.n + m }} }}\n\
                 fn score() -> i64 {{ let c = C {{ n: 1 }}; return c.f(4); }}\n"
            ),
            5,
        ),
        (
            "bytes",
            format!(
                "{c}trait T {{ fn f(c: C, b: bytes) -> i64 }}\n\
                 impl T for C {{ fn f(c: C, b: array<u8>) -> i64 {{ \
                 let k: i64 = b.len(); return c.n + k; }} }}\n\
                 fn score() -> i64 {{ let c = C {{ n: 1 }}; let mut b: array<u8> = []; \
                 b.push(7); b.push(8); return c.f(b); }}\n"
            ),
            3,
        ),
        (
            "list",
            format!(
                "import std.vec;\n{c}trait T {{ fn f(c: C, v: Vec) -> i64 }}\n\
                 impl T for C {{ fn f(c: C, v: Vec<i64>) -> i64 {{ c.n + vec_len(v) }} }}\n\
                 fn score() -> i64 {{ let c = C {{ n: 1 }}; let mut v: Vec<i64> = vec_new(); \
                 v = vec_push(v, 5); return c.f(v); }}\n"
            ),
            2,
        ),
        (
            "map",
            format!(
                "import std.map;\n{c}trait T {{ fn f(c: C, m: Map) -> i64 }}\n\
                 impl T for C {{ fn f(c: C, m: map<i64, i64>) -> i64 {{ c.n + map_len(m) }} }}\n\
                 fn score() -> i64 {{ let c = C {{ n: 1 }}; let mut m: map<i64, i64> = {{}}; \
                 m.insert(4, 5); return c.f(m); }}\n"
            ),
            2,
        ),
    ];
    for (name, main, value) in rows {
        let modules: &[(&str, &str)] = if name == "alias" { &units } else { &[] };
        assert_build(&format!("trait_std_{name}"), &main, modules, value);
    }
}

#[test]
fn another_type_stays_refused() {
    let rows = [
        ("result", "(c: C) -> i64", "(c: C) -> i32", "3"),
        (
            "sign",
            "(c: C, k: i64) -> i64",
            "(c: C, k: u64) -> i64",
            "3",
        ),
        (
            "text",
            "(c: C, k: String) -> i64",
            "(c: C, k: i64) -> i64",
            "3",
        ),
        ("count", "(c: C) -> i64", "(c: C, k: i64) -> i64", "3"),
        (
            "element",
            "(c: C, v: array<i64>) -> i64",
            "(c: C, v: Vec<u8>) -> i64",
            "3",
        ),
        (
            "bytes",
            "(c: C, v: bytes) -> i64",
            "(c: C, v: Vec<i64>) -> i64",
            "3",
        ),
        ("map", "(c: C, m: Map) -> i64", "(c: C, m: Vec) -> i64", "3"),
    ];
    for (name, declared, written, body) in rows {
        let main = program(declared, written, body, "c.n + d.n");
        assert_refused(
            &format!("trait_other_{name}"),
            &main,
            &[],
            &["differs from the method"],
        );
    }
}

/// The line below was read as the value of the `return`, and ran.
#[test]
fn a_return_of_a_function_that_gives_unit_ends_it() {
    for (name, result) in [("unit", "unit"), ("parens", "()"), ("alias", "Nothing")] {
        let main = format!(
            "type Nothing = unit;\nstruct C {{ n: i64 }}\nfn more(c: C) {{ c.n = c.n + 7; }}\n\
             fn f(c: C) -> {result} {{\n    c.n = 3;\n    return\n    more(c)\n}}\n\
             fn score() -> i64 {{ let c = C {{ n: 1 }}; f(c); c.n }}\n"
        );
        assert_both(&format!("return_{name}"), &main, &[], 3);
    }
    let below = "fn f(a: i64) -> i64 {\n    return\n        a + 2\n}\nfn score() -> i64 { f(3) }\n";
    assert_both("return_value_below", below, &[], 5);
}

/// `mindc test` had no `.len()` for it; the build had.
#[test]
fn a_text_out_of_an_i64_has_its_length() {
    let given = "fn f(h: i64) -> i64 { let s: String = h; s.len() }\n\
                 fn score() -> i64 { let t: String = \"abc\"; f(t as i64) }\n";
    assert_both("text_given", given, &[], 3);
    let held = "struct P { h: i64 }\nfn score() -> i64 {\n let t: String = \"ab\";\n \
                let p = P { h: t as i64 };\n let s: String = p.h;\n s.len() }\n";
    assert_both("text_held", held, &[], 2);
}
