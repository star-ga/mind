// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The programs that a new user writes first: each one gives its value in the MLIR build and in
//! `mindc test`, and the native back end gives the same or refuses it by name. Beside a form that
//! is refused stands the form that the message names.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test first_programs_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both_true, assert_build, assert_native_equal_or_refused, assert_refused, check,
};

/// `score()` gives 1 when `body` leaves `want` in `r`.
fn program(body: &str, want: i64) -> String {
    format!(
        "fn score() -> i64 {{\n let mut r: i64 = 0;\n {body}\n if r == {want} {{ return 1; }}\n \
         return 0;\n}}\n"
    )
}

/// A `let` in a loop is the `let` of a function: the same literal has the same form in both.
#[test]
fn a_list_made_in_a_loop_is_filled_in_an_inner_loop() {
    let fill = "for i in 0..3 { a.push(i); } r = r + a[2] * 10 + a.len();";
    let rows = [
        ("literal", format!("for k in 0..2 {{ let mut a: array<i64> = []; {fill} }}"), 46),
        ("new", format!("for k in 0..2 {{ let mut a: array<i64> = array<i64>.new(); {fill} }}"), 46),
        ("outside", format!("let mut a: array<i64> = []; {fill}"), 23),
        (
            "while",
            "let mut k: i64 = 0; while k < 2 { let mut a: array<i64> = []; let mut i: i64 = 0; \
             while i < 3 { a.push(i); i = i + 1; } r = r + a[2]; k = k + 1; }"
                .into(),
            4,
        ),
        (
            "two_levels_deeper",
            "for k in 0..2 { let mut a: array<i64> = []; for i in 0..2 { for j in 0..2 { \
             for m in 0..2 { a.push(i * 4 + j * 2 + m); } } } r = r + a[7] + a.len(); }"
                .into(),
            30,
        ),
        (
            "in_a_branch",
            "for k in 0..2 { let mut a: array<i64> = []; for i in 0..3 { if i > 0 { a.push(i); } } \
             r = r + a[1]; }"
                .into(),
            4,
        ),
        (
            "rows",
            "for k in 0..2 { let mut b: array<array<i64>> = []; for i in 0..2 { \
             let mut a: array<i64> = []; for j in 0..2 { a.push(i * 2 + j); } b.push(a); } \
             r = r + b[1][1]; }"
                .into(),
            6,
        ),
        (
            "constants",
            "for k in 0..2 { let mut a: array<i64> = [1, 2]; a.push(k + 7); r = r + a[2]; }".into(),
            15,
        ),
        (
            "new_again",
            "for k in 0..2 { let mut a: array<i64> = [4, 5]; a = []; a.push(k); \
             r = r + a[0] + a.len(); }"
                .into(),
            3,
        ),
        (
            "bytes",
            "for k in 0..2 { let mut a: bytes = []; for i in 0..3 { a.push(200 + i); } \
             r = r + a.len(); }"
                .into(),
            6,
        ),
        (
            "small_numbers",
            "for k in 0..2 { let a: array<u8> = [1, 200]; r = r + (a[1] as i64); }".into(),
            400,
        ),
    ];
    for (name, body, want) in rows {
        let main = program(&body, want);
        // `mindc test` has no `push` for `array<i64>.new()` and for an empty `bytes`: it says so.
        match name {
            "new" | "bytes" => assert_build(&format!("first_list_{name}"), &main, &[], 1),
            name => assert_both_true(&format!("first_list_{name}"), &main, &[]),
        }
        assert_native_equal_or_refused(&format!("first_list_{name}"), &main, &[]);
    }
}

/// The arrays of a fixed length take the same way.
#[test]
fn a_fixed_array_made_in_a_loop_has_its_elements() {
    for (name, body, want) in [
        (
            "calculated",
            "for k in 0..2 { let a: [i64; 2] = [1, k + 2]; r = r + a[1]; }",
            5,
        ),
        (
            "floats",
            "for k in 0..2 { let a: [f64; 2] = [1.5, 2.5]; r = r + (a[1] * 2.0) as i64; }",
            10,
        ),
        (
            "float_store",
            "for k in 0..2 { let mut a: [f64; 2] = [1.5, 2.5]; a[1] = 7.5; r = r + (a[1] as i64); }",
            14,
        ),
        (
            "numbers",
            "for k in 0..2 { let mut a: [i64; 2] = [1, 2]; a[1] = k + 7; r = r + a[1]; }",
            15,
        ),
    ] {
        let main = program(body, want);
        assert_build(&format!("first_fixed_{name}"), &main, &[], 1);
        assert_native_equal_or_refused(&format!("first_fixed_{name}"), &main, &[]);
    }
}

/// `check` and the build refuse `main` with `words`, and no tool behind them says a word.
fn refused_by_name(stem: &str, main: &str, words: &[&str]) {
    let (status, said) = check(stem, main, &[]);
    assert_ne!(status, 0, "{stem}: check takes it\n{main}");
    for word in words {
        assert!(said.contains(word), "{stem}: {word:?} is absent\n{said}");
    }
    assert_refused(stem, main, &[], words);
}

/// A collection has no functions behind `::`: the message names the form to write, which builds.
#[test]
fn the_empty_collection_of_another_language_is_refused_with_the_form_to_write() {
    let list = "b.push(4); b.push(5); if b[1] == 5 && b.len() == 2 { return 1; } return 0;";
    let map = "b.insert(4, 5); return b.len();";
    let text = "return b.len() + 1;";
    for (wrong, ty, form, body) in [
        ("Vec::new()", "Vec<i64>", "vec_new()", list),
        ("Vec::with_capacity(4)", "array<i64>", "[]", list),
        ("Vec::from([1])", "array<i64>", "[]", list),
        ("Map::new()", "map<i64, i64>", "{}", map),
        ("HashMap::new()", "map<i64, i64>", "map_new()", map),
        ("String::new()", "String", "\"\"", text),
    ] {
        let main = |value: &str| {
            format!("fn score() -> i64 {{\n let mut b: {ty} = {value};\n {body}\n}}\n")
        };
        let stem = format!(
            "first_new_{}",
            wrong.split('(').next().expect("a path").replace("::", "_")
        );
        let path = wrong.split('(').next().expect("a path");
        let said = format!("`{path}` names nothing");
        refused_by_name(&stem, &main(wrong), &["E2003", &said, form]);
        assert_build(&format!("{stem}_twin"), &main(form), &[], 1);
        assert_native_equal_or_refused(&format!("{stem}_twin"), &main(form), &[]);
    }
    // A type of the program with such a name keeps its variants.
    let own = "enum Map { A(i64), B }\nfn score() -> i64 {\n match Map::A(1) { Map::A(v) => { \
               return v; } Map::B => { return 0; } }\n return 0;\n}\n";
    assert_build("first_new_own", own, &[], 1);
}

const RECORD: &str = "struct P { x: i64 }\ntrait T { fn m(self) -> i64; }\n\
                      impl T for P { fn m(self) -> i64 { return self.x; } }\n";

/// A written number is the address of no value: it is refused where a record or a list stands.
#[test]
fn a_written_number_is_no_record_and_no_list() {
    let record = "it would be read as the address of";
    for (name, main, words) in [
        (
            "result",
            "fn f() -> P { return 5; }\nfn score() -> i64 { return f().x; }",
            ["E2026", record],
        ),
        (
            "last_value",
            "fn f() -> P { 5 }\nfn score() -> i64 { return f().x; }",
            ["E2026", record],
        ),
        (
            "below_zero",
            "fn f() -> P { return -5; }\nfn score() -> i64 { return f().x; }",
            ["E2026", record],
        ),
        (
            "calculated",
            "fn f() -> P { return 2 + 3; }\nfn score() -> i64 { return f().x; }",
            ["E2026", record],
        ),
        (
            "branch",
            "fn f(n: i64) -> P { return if n > 1 { P { x: 2 } } else { 5 }; }\nfn score() -> i64 { return f(0).x; }",
            ["E2026", record],
        ),
        (
            "arm",
            "fn f(n: i64) -> P { return match n { 1 => P { x: 2 }, _ => 5 }; }\nfn score() -> i64 { return f(0).x; }",
            ["E2026", record],
        ),
        (
            "part",
            "fn f() -> Option<P> { return Some(5); }\nfn score() -> i64 { return 1; }",
            ["E2001", "expected the type `P`"],
        ),
        (
            "text",
            "fn f() -> String { return 5; }\nfn score() -> i64 { return f().len(); }",
            ["E2001", record],
        ),
        (
            "option",
            "fn f() -> Option<i64> { return 5; }\nfn score() -> i64 { return 1; }",
            ["E2001", record],
        ),
        (
            "fixed",
            "fn f() -> [i64; 2] { return 5; }\nfn score() -> i64 { return f()[0]; }",
            ["E2001", record],
        ),
        (
            "list_of_std",
            "fn score() -> i64 { return vec_len(5); }",
            ["E2026", "write the name of a list"],
        ),
        (
            "map_of_std",
            "fn score() -> i64 { return map_len(5); }",
            ["E2026", "write the name of a map"],
        ),
        (
            "text_of_std",
            "fn score() -> i64 { return string_len(5); }",
            ["E2001", record],
        ),
    ] {
        refused_by_name(
            &format!("first_number_{name}"),
            &format!("{RECORD}{main}\n"),
            &words,
        );
    }
}

/// The twins: a record that is written, the null, and a number that holds a real address.
#[test]
fn a_number_that_is_a_real_address_still_builds() {
    for (name, main) in [
        (
            "mark",
            "fn f() -> P { return -1; }\nfn score() -> i64 { let p: P = f(); \
             if p as i64 == -1 { return 1; } return 0; }",
        ),
        (
            "record",
            "fn f() -> P { return P { x: 1 }; }\nfn score() -> i64 { return f().x; }",
        ),
        (
            "cast",
            "fn a() -> i64 { let p: P = P { x: 1 }; return p as i64; }\nfn f() -> P { return a() as P; }\nfn score() -> i64 { return f().x; }",
        ),
        (
            "in_an_i64",
            "fn a() -> i64 { let p: P = P { x: 1 }; return p as i64; }\nfn f() -> P { return a(); }\nfn score() -> i64 { return f().x; }",
        ),
        (
            "null",
            "fn f() -> P { return 0; }\nfn score() -> i64 { let p: P = f(); if p as i64 == 0 { return 1; } return 0; }",
        ),
        (
            "list_of_std",
            "fn score() -> i64 { let v: array<i64> = [4]; return vec_len(v); }",
        ),
    ] {
        assert_build(
            &format!("first_address_{name}"),
            &format!("{RECORD}{main}\n"),
            &[],
            1,
        );
    }
}

/// A `for` takes no number behind its `in`; a list, a range and the handle of a list go on.
#[test]
fn a_loop_over_a_number_is_refused_and_a_loop_over_a_list_is_not() {
    let program = |from: &str, over: &str| {
        format!(
            "fn n_of(n: i64) -> i64 {{ return n; }}\nfn score() -> i64 {{\n let a: array<i64> = \
             [4, 5];\n let n: i64 = 5;\n {from}\n let mut s: i64 = 0;\n for x in {over} {{ \
             s = s + x; }}\n if s == 9 {{ return 1; }}\n return 0;\n}}\n"
        )
    };
    for (name, over, form) in [
        ("literal", "5", "write `0..5`"),
        ("name", "n", "write `0..n`"),
        ("calculated", "2 + 3", "write `0..n`"),
        ("result", "n_of(5)", "write `0..n`"),
        ("length", "a.len()", "write `0..n`"),
        ("element", "a[0]", "write `0..n`"),
        ("float", "5.5", "write `0..n`"),
    ] {
        refused_by_name(
            &format!("first_loop_{name}"),
            &program("", over),
            &["E2001", form],
        );
    }
    for (name, from, over) in [
        ("list", "", "a"),
        ("literal_list", "", "[4, 5]"),
        ("range", "", "4..6"),
        ("handle", "let h: i64 = a as i64;", "h"),
        ("keys", "let m: map<i64, i64> = {4: 1, 5: 1};", "m.keys()"),
        ("of_std", "", "vec_push(vec_push(vec_new(), 4), 5)"),
    ] {
        let main = program(from, over);
        assert_build(&format!("first_walk_{name}"), &main, &[], 1);
        assert_native_equal_or_refused(&format!("first_walk_{name}"), &main, &[]);
    }
}
