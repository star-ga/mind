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

/// The text of the warning for an end without a value.
const NO_VALUE: &str = "can come to its end without a value";
const ZERO: &str = "and such a call gives 0";

/// `f(1)` comes to the end of its function on a way that gives no value: it is the 0 that the
/// warning names, whatever stands on that way.
#[test]
fn a_call_without_a_value_gives_the_zero_of_its_warning() {
    let g = "fn g(n: i64) -> i64 { return n + 60; }\nfn h(n: i64) { if n > 0 { let z: i64 = 6; } }";
    let cut = "if n > 3 { return 9; }";
    let rows = [
        (
            "else_let",
            "i64",
            "if n > 3 { return 9; } else { let k: i64 = n + 100; }".into(),
        ),
        (
            "else_store",
            "i64",
            "let mut s: i64 = 0; if n > 3 { return 9; } else { s = 5; }".into(),
        ),
        (
            "value_beside",
            "i64",
            "if n > 3 { 9 } else { let k: i64 = 7; }".into(),
        ),
        (
            "one_branch",
            "i64",
            format!("let mut s: i64 = 0; {cut} if n > 0 {{ s = 5; }}"),
        ),
        (
            "inner_branch",
            "i64",
            format!(
                "{cut} if n > 0 {{ if n > 9 {{ 3 }} else {{ let k: i64 = 5; }} }} else {{ 4 }}"
            ),
        ),
        ("last_let", "i64", format!("{cut} let k: i64 = 5;")),
        ("block", "i64", format!("{cut} {{ let k: i64 = 66; }}")),
        (
            "region",
            "i64",
            format!("{cut} region {{ let k: i64 = 66; }}"),
        ),
        (
            "arm",
            "i64",
            "match n { 1 => { let k: i64 = 44; } _ => { return 9; } }".into(),
        ),
        (
            "after_a_call",
            "i64",
            format!("{cut} g(n); let k: i64 = 5;"),
        ),
        (
            "after_a_branch",
            "i64",
            format!("{cut} if n > 0 {{ g(n) }} else {{ 4 }} let k: i64 = 5;"),
        ),
        ("call_of_nothing", "i64", format!("{cut} h(n)")),
        (
            "bool",
            "bool",
            "if n > 3 { return true; } else { let k: bool = true; }".into(),
        ),
        (
            "small",
            "u8",
            "if n > 3 { return 9; } else { let k: u8 = 7; }".into(),
        ),
        (
            "float",
            "f64",
            "if n > 3 { return 9.5; } else { let k: f64 = 7.5; }".into(),
        ),
    ];
    for (name, of, body) in rows {
        let main = format!(
            "{g}\nfn f(n: i64) -> {of} {{ {body} }}\nfn score() -> i64 {{\n let r: {of} = f(1);\n \
             if r as i64 == 0 {{ return 1; }}\n return 0;\n}}\n"
        );
        let stem = format!("first_end_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert!(
            status == 0 && said.contains(NO_VALUE) && said.contains(ZERO),
            "{stem}:\n{said}"
        );
        assert_both_true(&stem, &main, &[]);
        assert_native_equal_or_refused(&stem, &main, &[]);
    }
}

/// Without a result type the read of such a call is warned, and it is the same 0.
#[test]
fn a_read_of_a_function_without_a_result_type_gives_the_zero_of_its_warning() {
    for (name, body) in [
        (
            "else_let",
            "if n > 3 { return 9; } else { let k: i64 = 5; }",
        ),
        (
            "store",
            "let mut s: i64 = 0; if n > 3 { return 9; } if n > 0 { s = 5; }",
        ),
    ] {
        let main = format!("fn f(n: i64) {{ {body} }}\nfn score() -> i64 {{ return f(1) + 1; }}\n");
        let stem = format!("first_read_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert!(status == 0 && said.contains(ZERO), "{stem}:\n{said}");
        assert_both_true(&stem, &main, &[]);
    }
}

/// The twins: the last expression is the value, and a `;` behind it drops nothing in this release.
/// Its warning names the `;` and says no value.
#[test]
fn a_way_that_ends_in_an_expression_gives_its_value() {
    let g = "fn g(n: i64) -> i64 { return n + 60; }";
    for (name, body, warned) in [
        ("tail", "if n > 3 { 9 } else { n + 60 }", false),
        (
            "return",
            "if n > 3 { return 9; } else { let k: i64 = n + 60; return k; }",
            false,
        ),
        (
            "let_then_value",
            "if n > 3 { return 9; } let k: i64 = n + 60; k",
            false,
        ),
        ("semicolon", "if n > 3 { return 9; } else { g(n); }", true),
        ("semicolon_value", "if n > 3 { 9 } else { n + 60; }", true),
    ] {
        let main = format!(
            "{g}\nfn f(n: i64) -> i64 {{ {body} }}\nfn score() -> i64 {{\n \
             if f(1) == 61 && f(4) == 9 {{ return 1; }}\n return 0;\n}}\n"
        );
        let stem = format!("first_value_{name}");
        let (status, said) = check(&stem, &main, &[]);
        assert_eq!(status, 0, "{stem}:\n{said}");
        assert_eq!(said.contains(NO_VALUE), warned, "{stem}:\n{said}");
        assert!(!said.contains(ZERO), "{stem}:\n{said}");
        assert_eq!(
            said.contains("a `;` stands behind"),
            warned,
            "{stem}:\n{said}"
        );
        assert_both_true(&stem, &main, &[]);
        assert_native_equal_or_refused(&stem, &main, &[]);
    }
}

/// Each function that std gives is in the build, also the ones that no C part of the runtime has.
#[test]
fn a_function_of_std_that_check_takes_is_in_the_build() {
    for (name, main) in [
        (
            "free",
            "import std.vec;\nfn score() -> i64 {\n let mut v: Vec = vec_push(vec_new(), 4);\n \
             let n: i64 = vec_free(v);\n v = vec_push(v, 7);\n \
             if n == 0 && vec_len(v) == 1 && vec_get(v, 0) == 7 { return 1; }\n return 0;\n}\n",
        ),
        (
            "zeroed",
            "import std.vec;\nfn score() -> i64 {\n let at: i64 = vec_zeroed(3);\n \
             if at != 0 && __mind_load_i64(at + 16) == 0 && vec_zeroed(0) == 0 { return 1; }\n \
             return 0;\n}\n",
        ),
        (
            "own_name",
            "fn vec_free(v: i64) -> i64 { return v - 1; }\n\
             fn map_str_key_eq(a: i64, b: i64) -> i64 { return a + b; }\n\
             fn score() -> i64 { return vec_free(map_str_key_eq(1, 1)); }\n",
        ),
    ] {
        let stem = format!("first_std_{name}");
        assert_eq!(check(&stem, main, &[]).0, 0, "{stem}: check");
        assert_build(&stem, main, &[], 1);
        assert_native_equal_or_refused(&stem, main, &[]);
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

/// A function without `pub` of a module that no build compiles is refused by its name.
#[test]
fn a_private_function_of_std_that_no_build_has_is_refused_in_check() {
    for (module, call) in [
        ("vec", "vec_bounds_stop(0)"),
        ("map", "map_str_key_eq(0, 0)"),
        ("map", "map_record_check(0, 0, 0, 0)"),
        ("string", "string_utf8_span(0, 0, 0)"),
    ] {
        let name = call.split('(').next().expect("a name");
        let main = format!("import std.{module};\nfn score() -> i64 {{ return {call}; }}\n");
        let (said, of) = (
            format!("`{name}` names nothing here"),
            format!("`std.{module}`"),
        );
        refused_by_name(
            &format!("first_private_{name}"),
            &main,
            &["E2003", &said, &of],
        );
    }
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

/// A project whose own file gives a function with a name that the runtime has now: a bare call in
/// another file means that function, as before, also beside an import of `std.vec`.
#[test]
fn a_function_of_the_project_keeps_its_name_beside_the_one_of_std() {
    let util = "pub fn vec_free(v: i64) -> i64 { return v - 6; }\n\
                pub fn vec_zeroed(n: i64) -> i64 { return n + 1; }\n";
    let score = "fn score() -> i64 { return vec_free(vec_zeroed(6)); }\n";
    for (name, imports) in [
        ("alone", "import util;\n"),
        ("beside_std", "import util;\nimport std.vec;\n"),
    ] {
        let main = format!("{imports}{score}");
        assert_build(
            &format!("first_project_{name}"),
            &main,
            &[("util", util)],
            1,
        );
    }
}
