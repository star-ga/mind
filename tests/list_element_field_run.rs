// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `a[i].f` is a place of the record that the list holds: it is read, stored and stored with an
//! operator, in each place that a list stands, for each type of a field. `a[i].m()` calls the
//! method of that record. `Vec<T>` that a program writes is the list `array<T>`, with every
//! method of it. Each program runs with both names.
//!
//! `mindc test` reads each of these rows. A build reads those that name their test as built and
//! refuses the others, as release 0.10.8 did: a record of another layout can come into a list on
//! more ways than the check can follow. A release that follows them all builds each row again.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_build, assert_refused, check, eval_passes, printed_text,
};

/// A record with a record in it, and a list of two of them. `LIST` is the name of the list type.
const HEAD: &str = "struct Q { a: i64, x: i64 }\nstruct P { x: i64, y: i64, q: Q }\n\
    fn p(x: i64, y: i64) -> P { return P { x: x, y: y, q: Q { a: 0, x: x * y } }; }\n\
    fn mk() -> LIST<P> { let mut a: LIST<P> = []; a.push(p(1, 2)); a.push(p(3, 4)); return a; }\n";

/// Name, the declarations behind [`HEAD`], and `score()`.
type Row = (&'static str, &'static str, i64);

#[rustfmt::skip]
const PLACES: &[Row] = &[
    ("read", "fn score() -> i64 { let a = mk(); return a[1].y; }", 4),
    ("literal", "fn score() -> i64 { let a: LIST<P> = [p(1, 2), p(3, 4)]; return a[1].y; }", 4),
    ("no_written_type", "fn score() -> i64 { let mut a = [p(1, 2)]; a.push(p(3, 4)); return a[1].y; }", 4),
    ("of_a_call", "fn score() -> i64 { return mk()[1].y; }", 4),
    ("get", "fn score() -> i64 { let a = mk(); return a.get(1).y; }", 4),
    ("pop", "fn score() -> i64 { let mut a = mk(); return a.pop().y * 10 + a.len(); }", 41),
    ("parameter", "fn f(a: LIST<P>, i: i64) -> i64 { return a[i].y; }\n\
        fn score() -> i64 { return f(mk(), 1); }", 4),
    ("borrowed_parameter", "fn f(a: &LIST<P>, i: i64) -> i64 { return a[i].y * a.len(); }\n\
        fn score() -> i64 { let a = mk(); return f(&a, 1); }", 8),
    ("mutable_borrow", "fn f(a: &mut LIST<P>) -> i64 { a[1].y = 7; return 0; }\n\
        fn score() -> i64 { let mut a = mk(); return f(&mut a) + a[1].y; }", 7),
    ("list_in_a_field", "struct B { n: i64, v: LIST<P> }\n\
        fn score() -> i64 { let mut b = B { n: 1, v: mk() }; b.v[0].y = 20; b.v.push(p(5, 6)); \
        return b.v[0].y + b.v[2].y; }", 26),
    ("list_of_lists", "fn score() -> i64 { let mut a: LIST<LIST<P>> = []; a.push(mk()); \
        a[0][1].y += 2; return a[0][1].y; }", 6),
    ("payload", "enum E { A(LIST<P>), B }\n\
        fn score() -> i64 { match E::A(mk()) { E::A(w) => { return w[1].q.x + w[0].y; } E::B => { return 0; } } }", 14),
    ("condition", "fn score() -> i64 { let a = mk(); if a[0].x < a[1].x { return 1; } return 0; }", 1),
    ("loop_condition", "fn score() -> i64 { let a = mk(); let mut i = 0; \
        while i < 2 && a[i].x < 9 { i = i + 1; } return i; }", 2),
    ("sum", "fn score() -> i64 { let a = mk(); let mut s = 0; \
        for i in 0..a.len() { s = s + a[i].x * a[i].y; } return s; }", 14),
    ("list_in_the_record_of_a_payload", "struct B { n: i64, v: LIST<P> }\nenum E { A(LIST<B>), N }\n\
        fn score() -> i64 { match E::A([B { n: 1, v: mk() }]) { E::A(w) => { return w[0].v[1].y; } E::N => { return 0; } } }", 4),
    ("list_in_each_pass", "fn score() -> i64 { let mut a: LIST<LIST<P>> = []; a.push(mk()); a.push(mk()); \
        let mut s = 0; for r in a { s = s + r[1].y; } return s; }", 8),
    ("inner_name", "fn score() -> i64 { let a = mk(); if a[0].x == 1 { let a: LIST<Q> = [Q { a: 5, x: 9 }]; \
        return a[0].x; } return a[0].x; }", 9),
    ("nested", "fn score() -> i64 { let mut a = mk(); a[0].q.x += 5; a[1].q.x = 3; \
        return a[0].q.x * 10 + a[1].q.x; }", 73),
    ("alias_of_the_record", "type Al = P;\nstruct Far { z: i64, p: Al }\nfn far() -> Far { return Far { z: 1, p: p(3, 4) }; }\n\
        fn score() -> i64 { let fs = [far()]; return fs[0].p.y + far().p.q.x; }", 16),
];

#[rustfmt::skip]
const STORES: &[Row] = &[
    ("store", "fn score() -> i64 { let mut a = mk(); a[1].y = 9; return a[1].y * 10 + a[1].x; }", 93),
    ("store_in_a_loop", "fn score() -> i64 { let mut a = mk(); \
        for i in 0..2 { a[i].y = a[i].y * 5 + i; } return a[0].y + a[1].y; }", 31),
    ("each_operator", "fn score() -> i64 { let mut a = mk(); a[0].y -= 1; a[1].y *= 3; a[1].y -= 2; \
        a[1].x <<= 3; a[1].x |= 1; return a[0].y + a[1].y + a[1].x; }", 36),
    // `next` gives another index at each call: one call for each statement.
    ("index_runs_one_time", "fn next(c: LIST<i64>) -> i64 { c.push(1); return c.len() - 1; }\n\
        fn score() -> i64 { let mut a = mk(); let c: LIST<i64> = []; a[next(c)].x += 6; a[next(c)].x += 1; \
        return a[0].x * 10 + a[1].x + c.len() * 50; }", 174),
    ("seen_by_another_name", "fn score() -> i64 { let mut a = mk(); let r = a[0]; a[0].x = 9; return r.x; }", 9),
    ("swap", "fn score() -> i64 { let mut a = mk(); let t = a[0].x; a[0].x = a[1].x; a[1].x = t; \
        return a[0].x * 10 + a[1].x; }", 31),
];

#[rustfmt::skip]
const FIELDS: &[Row] = &[
    ("string", "struct S { n: i64, s: string }\n\
        fn score() -> i64 { let mut a: LIST<S> = []; a.push(S { n: 1, s: \"abc\" }); a[0].s = \"hello\"; \
        if a[0].s == \"hello\" && a[0].s != \"abc\" { return a[0].s.len(); } return 0; }", 5),
    ("float", "struct S { n: i64, f: f64 }\n\
        fn score() -> i64 { let mut a: LIST<S> = []; a.push(S { n: 1, f: 1.5 }); a[0].f += 0.25; \
        a[0].f = a[0].f * 2.0; if a[0].f == 3.5 { return 1; } return 0; }", 1),
    ("float_sum", "struct S { f: f64 }\n\
        fn sum(a: LIST<S>) -> f64 { let mut s: f64 = 0.0; for i in 0..a.len() { s = s + a[i].f * a[i].f; } return s; }\n\
        fn score() -> i64 { let a: LIST<S> = [S { f: 1.5 }, S { f: 2.0 }]; if sum(a) == 6.25 { return 1; } return 0; }", 1),
    ("bool", "struct S { n: i64, b: bool }\n\
        fn score() -> i64 { let a: LIST<S> = [S { n: 1, b: true }, S { n: 1, b: false }]; let mut r = 0; \
        if a[0].b { r = r + 1; } if !a[1].b { r = r + 2; } return r; }", 3),
    ("narrow", "struct S { a: i32, b: u8, c: u32 }\n\
        fn score() -> i64 { let mut a: LIST<S> = [S { a: -1, b: 255, c: 4294967295 }]; a[0].a += -1; a[0].b += 1; \
        a[0].c += 1; if a[0].a == -2 && a[0].b == 0 && a[0].c == 0 { return 1; } return 0; }", 1),
    ("unsigned", "struct S { u: u64 }\n\
        fn score() -> i64 { let a: LIST<S> = [S { u: 18446744073709551615 }]; if a[0].u > 5 { return 1; } return 0; }", 1),
    ("list", "struct S { v: LIST<i64> }\n\
        fn score() -> i64 { let mut a: LIST<S> = [S { v: [1, 2] }]; a[0].v.push(3); a[0].v[0] = 2; \
        return a[0].v[0] * 10 + a[0].v.len(); }", 23),
    ("enum", "enum C { R, G }\nstruct S { c: C, o: Option<i64> }\n\
        fn score() -> i64 { let a: LIST<S> = [S { c: C::G, o: Some(3) }]; \
        match a[0].c { C::R => { return 0; } C::G => {} } match a[0].o { Some(v) => { return v; } None => { return 0; } } }", 3),
];

#[rustfmt::skip]
const METHODS: &[Row] = &[
    ("function_of_the_record", "fn p_plus(r: P, k: i64) -> i64 { return r.x + r.y + k; }\n\
        fn score() -> i64 { let a = mk(); return a[1].plus(5) + a[0].plus(0); }", 15),
    ("method_of_a_trait", "trait Area { fn area(self) -> i64; }\nimpl Area for P { fn area(self) -> i64 { return self.x * self.y; } }\n\
        fn score() -> i64 { let a = mk(); let mut s = 0; for i in 0..2 { s = s + a[i].area(); } return s; }", 14),
    ("result_of_a_method", "fn p_same(r: P) -> P { return r; }\n\
        fn score() -> i64 { let a = mk(); return a[1].same().same().y; }", 4),
];

/// The methods and the forms of a list, for numbers and texts.
#[rustfmt::skip]
const LISTS: &[Row] = &[
    ("push_get_len", "fn score() -> i64 { let mut v: LIST<i64> = []; v.push(4); v.push(5); return v.get(0) * 10 + v[1] + v.len(); }", 47),
    ("set", "fn score() -> i64 { let mut v: LIST<i64> = [1, 2]; v[0] = 7; return v[0] + v[1]; }", 9),
    ("of_std", "fn score() -> i64 { let mut v: LIST<i64> = vec_new(); v.push(4); v = vec_push(v, 5); return v[0] + vec_get(v, 1); }", 9),
    ("pop_remove", "fn score() -> i64 { let mut v: LIST<i64> = [3, 4, 5]; let a = v.remove(1); let b = v.pop(); return a * 10 + b + v.len(); }", 46),
    ("argument_and_result", "fn f(v: LIST<i64>) -> LIST<i64> { return [v[0], 6]; }\nfn score() -> i64 { let w = f([4, 5]); return w[0] + w[1]; }", 10),
    ("each", "fn f(v: LIST<i64>) -> i64 { let mut s = 0; for x in v { s = s + x; } return s; }\nfn score() -> i64 { return f([4, 5]); }", 9),
    ("field", "struct B { v: LIST<i64> }\nfn score() -> i64 { let mut b = B { v: [4] }; b.v.push(5); return b.v[0] + b.v[1] + b.v.len(); }", 11),
    ("texts", "fn score() -> i64 { let mut v: LIST<String> = []; v.push(\"hello\"); v.push(\"a\"); if v[1] == \"a\" { return v[0].len(); } return 0; }", 5),
    ("each_text_of_a_borrow", "fn f(v: &LIST<string>) -> i64 { for s in v { return s.len(); } return 0; }\n\
        fn score() -> i64 { let v: LIST<string> = [\"hello\"]; return f(&v); }", 5),
    ("each_list_of_a_borrow", "fn f(v: &LIST<LIST<i64>>) -> i64 { for r in v { return r[1]; } return 0; }\n\
        fn score() -> i64 { let v: LIST<LIST<i64>> = [[5, 6]]; return f(&v); }", 6),
    ("bytes_wrap", "fn score() -> i64 { let v: LIST<u8> = [200, 100]; let n = v[0] + v[1]; return n as i64; }", 44),
];

fn with(list: &str, source: &str) -> String {
    source.replace("LIST", list)
}

/// Release 0.10.8 refused these with a text that has no code.
#[rustfmt::skip]
const NO_CODE: &[&str] = &[
    "Vec_bool", "Vec_narrow", "Vec_unsigned", "Vec_list", "Vec_enum",
    "Vec_each_list_of_a_borrow", "array_each_list_of_a_borrow",
];

/// The rows of `built` give their value, and each build refuses the others.
fn run(head: &str, rows: &[Row], built: &[&str]) {
    for (stem, source, expected) in rows {
        for list in ["array", "Vec"] {
            let main = with(list, &format!("{head}{source}"));
            let name = format!("{list}_{stem}");
            if built.contains(&name.as_str()) {
                assert_build(&name, &main, &[], *expected);
            } else if NO_CODE.contains(&name.as_str()) {
                assert_refused(&name, &main, &[], &["missing type information"]);
            } else {
                assert_refused(&name, &main, &[], &["E6009"]);
            }
        }
    }
}

#[test]
fn a_field_of_an_element_in_each_place() {
    let built = [
        "array_literal",
        "array_no_written_type",
        "array_list_in_each_pass",
    ];
    run(HEAD, PLACES, &built);
}

#[test]
fn a_store_in_a_field_of_an_element() {
    run(HEAD, STORES, &[]);
}

#[test]
fn a_field_of_each_type() {
    #[rustfmt::skip]
    let built = ["array_bool", "array_narrow", "array_unsigned", "array_list", "array_enum"];
    run("", FIELDS, &built);
}

#[test]
fn a_method_of_an_element() {
    run(HEAD, METHODS, &[]);
}

#[test]
fn a_vec_with_a_written_element_is_a_list() {
    let refused = ["texts", "each_text_of_a_borrow", "each_list_of_a_borrow"];
    let built = LISTS.iter().filter(|row| !refused.contains(&row.0));
    let built = built.flat_map(|row| [format!("array_{}", row.0), format!("Vec_{}", row.0)]);
    let built: Vec<String> = built.collect();
    let built: Vec<&str> = built.iter().map(String::as_str).collect();
    run("", LISTS, &built);
}

/// `mindc test` gives the values of a build. It refuses by name what it has not yet: `get`, `pop`,
/// and a `push` on a list without a written type.
#[test]
fn the_tests_of_a_program_read_the_same_list() {
    for (head, rows) in [(HEAD, PLACES), (HEAD, STORES), ("", FIELDS)] {
        for (stem, source, expected) in rows {
            for list in ["array", "Vec"] {
                let main = with(list, &format!("{head}{source}"));
                let (ok, log) = eval_passes(&format!("{list}_{stem}"), &main, &[], *expected);
                if ["get", "pop", "no_written_type"].contains(stem) {
                    assert!(log.contains("unsupported"), "{list}_{stem}: refused\n{log}");
                } else {
                    assert!(ok, "{list}_{stem}: mindc test must give {expected}\n{log}");
                }
            }
        }
    }
    let wrong = with("Vec", &format!("{HEAD}{}", PLACES[0].1));
    assert!(!eval_passes("wrong_score", &wrong, &[], 5).0);
}

/// The record, the list in a field, the result and the payload come from another module.
#[test]
fn a_list_of_another_module() {
    const MAIN: &str = "import kit;\nfn score() -> i64 {\n    let mut b = kit.bag();\n    \
        b.v[1].y += 1;\n    b.v.push(kit.point(7));\n    let l = kit.points();\n    \
        let mut s = b.v[1].y * 10 + b.v[2].y + l[0].y;\n    \
        match kit.found() { kit.F::Some2(w) => { s = s + w[1].y; } kit.F::No => {} }\n    return s;\n}\n";
    const LIB: &str = "pub struct P { x: i64, y: i64 }\npub struct B { n: i64, v: LIST<P> }\n\
        pub enum F { Some2(LIST<P>), No }\n\
        pub fn point(y: i64) -> P { return P { x: 0, y: y }; }\n\
        pub fn points() -> LIST<P> { return [point(1), point(2)]; }\n\
        pub fn bag() -> B { return B { n: 0, v: points() }; }\n\
        pub fn found() -> F { return F::Some2(points()); }\n\
        pub fn bytes() -> LIST<u8> { return [200, 100]; }\n\
        pub fn first(v: LIST<u64>) -> u64 { return v[0]; }\n\
        pub fn sum(v: LIST<P>) -> i64 { let mut s = 0; for p in v { s = s + p.y; } return s; }\n";
    const BARE: &str = "import kit;\nfn score() -> i64 {\n    let b = bytes();\n    \
        let n = b[0] + b[1];\n    return points()[1].y + points().len() + n as i64;\n}\n";
    const ARGUMENT: &str = "import kit;\nfn score() -> i64 {\n    \
        if kit.first([18446744073709551615]) > 5 { return kit.sum([kit.point(4), kit.point(5)]); }\n    return 0;\n}\n";
    for list in ["array", "Vec"] {
        let lib = with(list, LIB);
        let modules: Modules = &[("kit", &lib)];
        for (stem, main, expected) in [
            ("far", MAIN, 40),
            ("bare", BARE, 48),
            ("argument", ARGUMENT, 9),
        ] {
            let name = format!("{list}_{stem}");
            if stem == "argument" {
                assert_build(&name, main, modules, expected);
            } else {
                assert_refused(&name, main, modules, &["E6009"]);
                let (ok, log) = eval_passes(&name, main, modules, expected);
                assert!(ok, "{name}: mindc test must give {expected}\n{log}");
            }
        }
    }
}

/// A borrow without `mut` reads the list: no store and no `push` goes through it. One with `mut`
/// writes into the list of the caller.
#[test]
fn a_borrow_without_mut_only_reads_the_list() {
    let score = "fn score() -> i64 { let mut a: LIST<i64> = [1]; let k = f(BORROW); return a[0] + a.len() + k; }";
    for (stem, stmt, right) in [
        ("read", "return a[0] + a.len();", 4),
        ("store", "a[0] = 7; return 0;", 8),
        ("add", "a[0] += 7; return 0;", 9),
        ("push", "a.push(7); return 0;", 3),
    ] {
        for list in ["array", "Vec"] {
            for (of, borrow) in [("&", "&a"), ("&mut ", "&mut a")] {
                let source = format!("fn f(a: {of}LIST<i64>) -> i64 {{ {stmt} }}\n{score}");
                let main = with(list, &source.replace("BORROW", borrow));
                let stem = format!("{list}_{stem}_{}", of.len());
                if of == "&" && !stmt.starts_with("return") {
                    assert_refused(&stem, &main, &[], &["error"]);
                } else {
                    assert_build(&stem, &main, &[], right);
                }
            }
        }
    }
}

/// The length and an element of a list are printed as numbers, with each name of the list.
#[test]
fn the_length_of_a_list_is_printed() {
    let source = "struct B { v: LIST<i64> }\nfn f(v: LIST<i64>, r: &LIST<i64>, b: B) -> i64 {\n    \
        print(v.length()); print(r.length); print(b.v.length()); print(b.v.length);\n    \
        let n = v.length; print(n); print(v.length() + v[0]); print(v.len());\n    return 0;\n}\n\
        fn score() -> i64 { let v: LIST<i64> = [5, 6]; return f(v, &v, B { v: v }); }";
    for list in ["array", "Vec"] {
        let main = with(list, source);
        if let Some(text) = printed_text(&format!("{list}_length"), &main) {
            assert_eq!(
                text.split_whitespace().collect::<Vec<_>>(),
                ["2", "2", "2", "2", "2", "7", "2"],
                "{list}"
            );
        }
    }
}

/// An index outside of the list stops the program, for a read and for a store. A build reads the
/// element with a name, and refuses the two lines without one.
#[test]
fn an_index_outside_of_the_list_stops() {
    for (stem, stmt) in [
        ("read", "return a[2].y;"),
        ("store", "a[2].y = 1; return 0;"),
    ] {
        let main = format!("{HEAD}fn score() -> i64 {{ let mut a = mk(); {stmt} }}");
        assert_refused(
            &format!("outside_{stem}"),
            &with("Vec", &main),
            &[],
            &["E6009"],
        );
    }
    for (stem, stmt) in [
        ("read", "let e: P = a[2]; return e.y;"),
        ("store", "let mut e: P = a[2]; e.y = 1; return 0;"),
    ] {
        let main = format!("{HEAD}fn score() -> i64 {{ let mut a = mk(); {stmt} }}");
        let main = with("array", &main);
        assert_build(&format!("outside_name_{stem}"), &main, &[], 77);
    }
}

/// An element that is no record has no field, and the record `Vec` alone names no element.
#[test]
fn an_element_without_the_field_is_refused() {
    let rows = [
        (
            "number",
            "fn score() -> i64 { let a: LIST<i64> = [1, 2]; return a[0].y; }",
        ),
        (
            "other_name",
            "fn score() -> i64 { let a = mk(); return a[0].z; }",
        ),
        (
            "store_other_name",
            "fn score() -> i64 { let mut a = mk(); a[0].z = 1; return 0; }",
        ),
        (
            "no_method",
            "fn score() -> i64 { let a = mk(); return a[0].area(); }",
        ),
        (
            "bare",
            "import std.vec;\nfn f(a: Vec) -> i64 { return a[0].y; }\nfn score() -> i64 { return 0; }",
        ),
    ];
    for (stem, source) in rows {
        for list in ["array", "Vec"] {
            let main = with(list, &format!("{HEAD}{source}"));
            assert_refused(&format!("{list}_{stem}"), &main, &[], &[]);
        }
    }
}

/// What a `Vec` with a written element did before stays: a `push` in a value, a constant.
#[test]
fn right_programs_with_a_vec_stay() {
    #[rustfmt::skip]
    let rows: [Row; 4] = [
        ("push_in_a_value", "fn score() -> i64 { let mut v: Vec<i64> = vec_new(); v.push(4); let w = v.push(5); return v.get(0) + w.get(1); }", 9),
        ("constant", "const T: Vec<i64> = [4, 5];\nfn score() -> i64 { return T[0] + T[1]; }", 9),
        ("own_record_and_method", "struct Vec { a: i64, b: i64 }\nfn vec_push(v: Vec, k: i64) -> i64 { return v.a + k; }\nfn score() -> i64 { let v: Vec<i64> = Vec { a: 3, b: 4 }; return v.push(6); }", 9),
        ("own_record", "struct Vec { a: i64, b: i64 }\nfn score() -> i64 { let v: Vec = Vec { a: 5, b: 7 }; return v.a + v.b; }", 12),
    ];
    for (stem, main, expected) in rows {
        assert_eq!(check(stem, main, &[]).0, 0, "{stem}: check");
        assert_build(stem, main, &[], expected);
    }
}
