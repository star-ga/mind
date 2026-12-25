// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A called record field beside a function of the record's name that takes another record: the
//! call reads the field, and a warning says that the function is not called.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test field_call_warn_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{Modules, assert_build, check};

const HELD: &str = "struct P { a: i64, v: i64 }\nstruct Q { get: P }\n\
    fn q_get(p: P) -> i64 { return p.v; }\n";
const WARNED: &str = "the call reads the field `get` of `Q`";

/// `f` gives out the address of the record: `score()` does not depend on its value.
fn program(f: &str, call: &str) -> String {
    format!(
        "{HELD}{f}\nfn score() -> i64 {{\n    let n: i64 = {call};\n    \
         if n == 0 {{ return 1; }}\n    return 6;\n}}"
    )
}

/// The ways that are not followed as a number: each builds, and says at the call what it reads.
#[test]
fn a_called_record_field_is_never_read_in_silence() {
    let new = "Q { get: P { a: 1, v: 6 } }";
    let reference = program(
        "fn f(q: &Q) -> i64 { return q.get(); }\nfn g() -> i64 {\n    \
         let q = Q { get: P { a: 1, v: 6 } };\n    return f(&q);\n}",
        "g()",
    );
    let branch = format!(
        "fn f(c: i64) -> i64 {{\n    let mut q = {new};\n    \
         if c > 0 {{ q = Q {{ get: P {{ a: 2, v: 7 }} }}; }}\n    return q.get();\n}}"
    );
    let sum = format!("fn f() -> i64 {{\n    let q = {new};\n    return q.get() + 1;\n}}");
    for (stem, main) in [
        ("warn_reference", reference),
        ("warn_branch", program(&branch, "f(1)")),
        ("warn_sum", program(&sum, "f()")),
    ] {
        let (rc, log) = check(stem, &main, &[]);
        assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{log}");
        assert_eq!(
            log.matches(WARNED).count(),
            1,
            "{stem}: once a call:\n{log}"
        );
        assert_build(stem, &main, &[], 6);
    }
}

/// The function of the name can take other values too: it is not called, and the call says so.
#[test]
fn a_function_with_other_parameters_is_named_as_well() {
    for (stem, function) in [
        (
            "warn_two",
            "fn q_get(p: P, k: i64) -> i64 { return p.v + k; }",
        ),
        ("warn_narrow", "fn q_get(n: i32) -> i64 { return 3; }"),
        ("warn_number", "fn q_get(n: i64) -> i64 { return n; }"),
    ] {
        let main = format!(
            "struct P {{ a: i64, v: i64 }}\nstruct Q {{ get: P }}\n{function}\n\
             fn f(q: &Q) -> i64 {{ return q.get() + 1; }}\nfn score() -> i64 {{\n    \
             let q = Q {{ get: P {{ a: 1, v: 6 }} }};\n    if f(&q) == 0 {{ return 1; }}\n    \
             return 6;\n}}"
        );
        let (rc, log) = check(stem, &main, &[]);
        assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{log}");
        assert_eq!(log.matches(WARNED).count(), 1, "{stem}:\n{log}");
        assert_build(stem, &main, &[], 6);
    }
}

/// A `Vec` field is a handle as a record is: its address is no number in silence.
#[test]
fn a_called_container_field_as_a_number_is_not_silent() {
    let main = "import std.vec;\nstruct P { a: i64, v: i64 }\nstruct Q { get: Vec }\n\
        fn q_get(p: P) -> i64 { return p.v; }\n\
        fn score() -> i64 {\n    let q = Q { get: vec_new() };\n    return q.get();\n}";
    let (_, log) = check("warn_vec", main, &[]);
    assert!(log.contains("warn: "), "silent:\n{log}");
}

/// An `Option` field is read by the call as well: the function of another record gets nothing.
#[test]
fn a_called_option_field_is_the_field() {
    let main = "struct P { a: i64, v: i64 }\nstruct Q { get: Option<i64> }\n\
        fn q_get(p: P) -> i64 { return p.v; }\n\
        fn score() -> i64 {\n    let q = Q { get: Some(6) };\n    \
        if q.get().is_some() { return 6; }\n    return 0;\n}";
    let (rc, log) = check("warn_option", main, &[]);
    assert_eq!(rc, 0, "mindc check refused the program:\n{log}");
    assert_build("warn_option", main, &[], 6);
}

/// A method of a text or of a list means the function of std, also beside a function of the file
/// with its name: a warning names the function that is not called.
#[test]
fn a_function_of_the_file_that_std_hides_is_named() {
    let text = "use std.string;\nfn string_len(s: string) -> i64 { return 77; }\n";
    let list = "fn vec_len(v: array<i64>) -> i64 { return 77; }\n";
    for (stem, main, name, want) in [
        (
            "std_text",
            format!("{text}fn score() -> i64 {{ let s: String = \"abcd\"; return s.len(); }}"),
            "`string_len` of this file is not called",
            4,
        ),
        (
            "std_text_by_type",
            format!("{text}fn score() -> i64 {{ return String.len(\"abcd\"); }}"),
            "`string_len` of this file is not called",
            4,
        ),
        (
            "std_list",
            format!("{list}fn score() -> i64 {{ let v: array<i64> = [3, 4]; return v.len(); }}"),
            "`vec_len` of this file is not called",
            2,
        ),
    ] {
        let (rc, log) = check(stem, &main, &[]);
        assert_eq!(rc, 0, "{stem}:\n{log}");
        assert_eq!(log.matches(name).count(), 1, "{stem}: once a call:\n{log}");
        assert_build(stem, &main, &[], want);
    }
    // The function by its name, and a function that takes more values, are the ones of the file.
    let main = format!("{text}fn score() -> i64 {{ return string_len(\"abcd\"); }}");
    let (rc, log) = check("own_by_name", &main, &[]);
    assert!(rc == 0 && !log.contains("is not called"), "{log}");
    assert_build("own_by_name", &main, &[], 77);
}

/// A called number field is the plain read beside a function that takes no such record. A text
/// field keeps its report there: its address would leave as a number in silence.
#[test]
fn a_called_number_field_is_the_plain_read() {
    let program = |param: &str, call: &str| {
        format!(
            "struct Q {{ get: i64 }}\nstruct P {{ a: i64, get: i64, name: string }}\n\
             fn p_get(n: {param}) -> i64 {{ return 7; }}\n\
             fn p_name(n: {param}) -> i64 {{ return 7; }}\nfn score() -> i64 {{\n    \
             let p = P {{ a: 1, get: 20, name: \"12\" }};\n    let n: i64 = {call};\n    \
             return n;\n}}"
        )
    };
    for param in ["i32", "Q"] {
        let main = program(param, "p.get()");
        let (rc, log) = check(&format!("number_{param}"), &main, &[]);
        assert!(rc == 0 && !log.contains("and this is"), "{param}:\n{log}");
        assert_build(&format!("number_{param}"), &main, &[], 20);
        let main = program(param, "p.name()");
        let (_, log) = check(&format!("text_{param}"), &main, &[]);
        assert!(log.contains("and this is"), "silent, {param}:\n{log}");
    }
    let main = "enum Color { Red, Green }\nstruct P { a: i64, get: Color }\n\
        fn p_get(n: i32) -> i64 { return 3; }\n\
        fn score() -> i64 {\n    let p = P { a: 1, get: Color::Green };\n    \
        let c: Color = p.get();\n    if c == Color::Green { return 7; }\n    return 1;\n}";
    let (rc, log) = check("enum_field", main, &[]);
    assert!(rc == 0 && !log.contains("and this is"), "{log}");
    assert_build("enum_field", main, &[], 7);
    let (rc, log) = check("number_by_name", &program("i32", "p_get(p)"), &[]);
    assert!(rc != 0 && log.contains("E2001"), "{log}");
}

/// The same for a field that holds a tuple, a list or an enum with a value, and beside a function
/// of another file.
#[test]
fn a_called_field_of_any_kind_is_the_plain_read() {
    let beside = "fn p_get(n: i32) -> i64 { return 3; }\n\
                  fn size(v: array<i64>) -> i64 { return v.len(); }\n\
                  enum Shape { Sq(i64), Ci(i64) }\n";
    let rows = [
        (
            "tuple_field",
            "(i64, i64)",
            "get: (4, 6) }; let (x, y) = p.get(); return x + y + p_get(1);",
            13,
        ),
        (
            "tuple_with_a_text",
            "(string, i64)",
            "get: (\"cde\", 6) }; let (x, y) = p.get(); if x == \"cde\" { return y; } return 1;",
            6,
        ),
        (
            "list_field",
            "array<i64>",
            "get: [4, 6] }; return size(p.get()) + p_get(1);",
            5,
        ),
        (
            "enum_field_with_a_value",
            "Shape",
            "get: Shape::Ci(9) }; \
             return match p.get() { Shape::Sq(n) => 1, Shape::Ci(n) => n + p_get(1) };",
            12,
        ),
    ];
    for (stem, ty, body, want) in rows {
        let main = format!(
            "{beside}struct P {{ a: i64, get: {ty} }}\n\
             fn score() -> i64 {{ let p = P {{ a: 1, {body} }}"
        );
        let (rc, log) = check(stem, &main, &[]);
        assert!(rc == 0 && !log.contains("and this is"), "{stem}:\n{log}");
        assert_build(stem, &main, &[], want);
    }
    let main = "import other;\nstruct P { a: i64, get: i64 }\nfn score() -> i64 {\n    \
        let p = P { a: 1, get: 20 };\n    let k = other.p_get(1);\n    return p.get() + k;\n}";
    let other: Modules = &[("other", "pub fn p_get(n: i32) -> i64 { return 3; }\n")];
    let (rc, log) = check("number_beside_an_import", main, other);
    assert!(rc == 0 && !log.contains("and this is"), "{log}");
    assert_build("number_beside_an_import", main, other, 23);
}

/// The same where nothing but the method is in the file, where the function comes from an import,
/// and where the lowering has another word for the method. The status is the value: no `==` of a
/// test stands in the program.
#[test]
fn a_function_that_std_hides_is_named_in_each_form() {
    let own = "fn string_len(s: string) -> i64 { return 77; }\n";
    let import: Modules = &[(
        "counts",
        "pub fn vec_len(v: array<i64>) -> i64 { return 77; }\n",
    )];
    for (stem, main, modules, name, want) in [
        (
            "std_alone",
            format!("{own}fn score() -> i64 {{ let s: string = \"abcd\"; return s.len(); }}"),
            &[][..],
            "`string_len` of this file is not called",
            4,
        ),
        (
            "std_import",
            "import counts;\nfn score() -> i64 { let v: array<i64> = [3, 4]; return v.len(); }"
                .to_string(),
            import,
            "`vec_len` of an import is not called",
            2,
        ),
        (
            "std_length",
            "fn map_len(m: Map) -> i64 { return 77; }\nfn score() -> i64 {\n    \
             let mut m: map<i64, i64> = {};\n    m.insert(1, 2);\n    return m.length();\n}"
                .to_string(),
            &[][..],
            "`map_len` of this file is not called",
            1,
        ),
    ] {
        let (rc, log) = check(stem, &main, modules);
        assert_eq!(rc, 0, "{stem}:\n{log}");
        assert_eq!(log.matches(name).count(), 1, "{stem}: once a call:\n{log}");
        assert_build(stem, &main, modules, want);
    }
    // std has no such method: the function of the file is called, and no line says otherwise.
    let main = "fn string_twice(s: string) -> i64 { return s.len() * 2; }\n\
        fn score() -> i64 { return String.twice(\"abcd\"); }";
    let (rc, log) = check("own_static", main, &[]);
    assert!(rc == 0 && !log.contains("is not called"), "{log}");
    assert_build("own_static", main, &[], 8);
}
