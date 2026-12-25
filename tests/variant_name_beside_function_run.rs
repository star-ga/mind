// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function and a variant of an enum have one name `X`: what does `X(3)` give?
//!
//! Where the program writes the type of the place, and it is the enum, the call builds the
//! variant. Everywhere else the function is called: an own, an imported, a std or a builtin
//! one, and beside one enum with the name or several. No place reads a number as an enum.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;

use std::path::Path;
use std::process::{Command, Output};

const ENUM: &str = "enum A { X(i64), Y, }\n";
const OTHER: &str = "enum B { Z, X(i64), }\n";
const FUNCTION: &str = "fn X(n: i64) -> i64 { return n + 40; }\n";
const HELPERS: &str = "struct S { e: A, }
enum W { K(A), N, }
fn read(e: A) -> i64 { return match e { A::X(v) => v, A::Y => 9, }; }
fn give() -> A { return X(3); }
fn tail() -> A { X(3) }
fn some() -> Option<A> { return Some(X(3)); }
fn done() -> Result<A, i64> { return Ok(X(3)); }
fn free() -> A { let e = X(3); return e; }
fn same<T>(e: T) -> T { return e; }
";

/// Each body is a function `-> i64` that gives the number: 3 is the variant, 43 the function.
const PLACES: &[(&str, i64)] = &[
    ("let e: A = X(3); return read(e);", 3),
    ("return read(X(3));", 3),
    ("return read(give());", 3),
    ("return read(tail());", 3),
    ("return read(free());", 3),
    ("let s = S { e: X(3) }; return read(s.e);", 3),
    (
        "let mut s = S { e: A::Y }; s.e = X(3); return read(s.e);",
        3,
    ),
    (
        "let w = W::K(X(3)); return match w { W::K(e) => read(e), W::N => 8, };",
        3,
    ),
    ("return match X(3) { A::X(v) => v, A::Y => 9, };", 3),
    ("let mut e: A = A::Y; e = X(3); return read(e);", 3),
    (
        "let e = X(3); return match e { A::X(v) => v, A::Y => 9, };",
        3,
    ),
    ("let e = X(3); let f = e; return read(f);", 3),
    ("let (e, k) = (X(3), 1); return read(e);", 3),
    ("let t: (A, i64) = (X(3), 1); return read(t.0);", 3),
    (
        "let k = 1; let e: A = if k == 1 { X(3) } else { A::Y }; return read(e);",
        3,
    ),
    (
        "let k = 1; let e: A = match k { 1 => X(3), _ => A::Y, }; return read(e);",
        3,
    ),
    (
        "let mut s = 0; for e in [X(1), X(2)] { s = s + read(e); } return s;",
        3,
    ),
    ("return match some() { Some(e) => read(e), None => 8, };", 3),
    ("return match done() { Ok(e) => read(e), Err(k) => 8, };", 3),
    (
        "let o = Some(X(3)); return match o { Some(e) => read(e), None => 8, };",
        3,
    ),
    ("let e: A = same(X(3)); return read(e);", 3),
    ("let n: i64 = same(X(3)); return n;", 43),
    ("return X(3);", 43),
    ("let n = X(3); return n;", 43),
    ("let n: i64 = X(3); return n;", 43),
    ("return X(X(0) - 37) + 0;", 43),
    ("let (n, k) = (X(3), 1); return n;", 43),
    (
        "let mut i = 0; while X(i) < 43 { i = i + 1; } return i + 40;",
        43,
    ),
    ("return match 1 { 1 if X(3) == 43 => 43, _ => 0, };", 43),
    (
        "let mut s = 0; for n in [X(1), X(2)] { s = s + n; } return s - 40;",
        43,
    ),
];

fn run(command: &mut Command) -> Output {
    let output = command.output().expect("a command");
    let text = String::from_utf8_lossy(&output.stderr);
    assert!(!text.contains("panicked"), "{command:?}\n{text}");
    output
}

fn write(dir: &Path, name: &str, text: &str) {
    std::fs::write(dir.join(name), text).expect("write");
}

/// Build the project of `files` and run it; `None` when the machine has no tools for it.
fn status(files: &[(&str, &str)]) -> Option<Result<Option<i32>, String>> {
    let dir = tempfile::tempdir().expect("a directory");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    write(dir.path(), "Mind.toml", manifest);
    files
        .iter()
        .for_each(|(name, text)| write(dir.path(), name, text));
    let out = dir.path().join("p.bin");
    let mut build = Command::new(common::mindc_bin());
    build.args(["build", "--backend", "mlir", "--no-cache", "--out"]);
    let built = run(build.arg(&out).current_dir(dir.path()));
    let text = String::from_utf8_lossy(&built.stderr).to_string();
    if !built.status.success() {
        if common::gate::is_capability_gap(&text) {
            common::gate::skipped("variant_name_beside_function_run", "no tools for a build");
            return None;
        }
        return Some(Err(text));
    }
    Some(Ok(run(&mut Command::new(&out)).status.code()))
}

fn gives(want: i32, files: &[(&str, &str)]) {
    if let Some(found) = status(files) {
        assert_eq!(found, Ok(Some(want)), "{files:?}");
    }
}

fn main_of(head: &str, body: &str) -> String {
    format!("{head}fn main() -> i64 {{ {body} }}\n")
}

/// One program with every place: its status is the number of the first wrong one, or 0.
fn places(head: &str) {
    let mut text = format!("{head}{HELPERS}");
    let mut body = String::new();
    for (i, (place, want)) in PLACES.iter().enumerate() {
        text += &format!("fn p{i}() -> i64 {{ {place} }}\n");
        body += &format!("if p{i}() != {want} {{ return {}; }} ", i + 1);
    }
    gives(
        0,
        &[("main.mind", &main_of(&text, &format!("{body}return 0;")))],
    );
}

#[test]
fn the_written_type_decides_beside_one_enum() {
    places(&format!("{ENUM}{FUNCTION}"));
}

#[test]
fn the_written_type_decides_beside_two_enums() {
    places(&format!("{ENUM}{OTHER}{FUNCTION}"));
}

#[test]
fn a_function_that_gives_the_enum_is_called() {
    let head = format!("{ENUM}fn X(n: i64) -> A {{ return A::X(n + 2); }}\n");
    for body in [
        "let e: A = X(3); return match e { A::X(v) => v, A::Y => 9, };",
        "let e = X(3); return match e { A::X(v) => v, A::Y => 9, };",
    ] {
        gives(5, &[("main.mind", &main_of(&head, body))]);
    }
}

/// `check` accepts `text` and warns that an enum value can leave the program as a number.
fn warned_address(text: &str) {
    let dir = tempfile::tempdir().expect("a directory");
    write(dir.path(), "main.mind", text);
    let mut check = Command::new(common::mindc_bin());
    let out = run(check
        .args(["check", "--no-fmt", "main.mind"])
        .current_dir(dir.path()));
    let log = [out.stdout, out.stderr].concat();
    let log = String::from_utf8_lossy(&log);
    let named = log.contains("an enum value with parts can leave the program as a number");
    assert!(out.status.success() && named, "{text}\n{log}");
}

#[test]
fn a_constructor_of_a_sum_is_a_name_like_the_others() {
    let head =
        "fn Some(n: i64) -> i64 { return n + 40; }\nfn Ok(n: i64) -> i64 { return n + 40; }\n";
    for (want, body) in [
        (
            5,
            "let o: Option<i64> = Some(5); return match o { Some(v) => v, None => 9, };",
        ),
        (5, "return match Ok(5) { Ok(v) => v, Err(e) => 9, };"),
        (45, "return Some(5);"),
        (45, "return Ok(5);"),
        (46, "return Some(5) + 1;"),
        (45, "let n = Some(5); return n;"),
    ] {
        gives(want, &[("main.mind", &main_of(head, body))]);
    }
    let err = "fn Err(n: i64) -> i64 { return n + 40; }\n";
    gives(45, &[("main.mind", &main_of(err, "return Err(5);"))]);
    let function = "pub fn Some(n: i64) -> i64 { return n + 40; }\n";
    let main = main_of("import defs;\n", "return Some(5);");
    gives(45, &[("main.mind", &main), ("defs.mind", function)]);
    // With no function of the name the call is the variant: what leaves is its address, as in
    // release 0.10.6, and `check` warns.
    warned_address(&main_of("", "return Some(5);"));
    warned_address(&main_of("", "return Ok(5);"));
}

#[test]
fn an_imported_function_is_called() {
    let function = "pub fn X(n: i64) -> i64 { return n; }\n";
    let enums = "pub enum C { X(i64), Y, }\n";
    for head in ["enum A { X, Y, }\n", ENUM, &format!("{ENUM}{OTHER}")] {
        let main = main_of(&format!("import defs;\n{head}"), "return X(7);");
        gives(7, &[("main.mind", &main), ("defs.mind", function)]);
    }
    let main = main_of("import defs;\n", "return X(7);");
    gives(
        7,
        &[
            ("main.mind", &main),
            ("defs.mind", &format!("{enums}{function}")),
        ],
    );
    let body = "let e: C = X(3); return match e { C::X(v) => v, C::Y => 9, };";
    let main = main_of(&format!("import defs;\n{FUNCTION}"), body);
    gives(3, &[("main.mind", &main), ("defs.mind", enums)]);
}

#[test]
fn a_function_of_std_is_called() {
    let length = "enum Op { string_len, neg, }\n";
    let second = "enum Oq { add, string_len, }\n";
    let body = "let s = \"hi\"; return string_len(s);";
    gives(2, &[("main.mind", &main_of(length, body))]);
    gives(
        2,
        &[("main.mind", &main_of(&format!("{length}{second}"), body))],
    );
    let count = "import std.vec;\nenum Op { vec_len, neg, }\n";
    let second = "enum Oq { add, vec_len, }\n";
    let body = "let v = vec_push(vec_push(vec_new(), 1), 2); return vec_len(v);";
    gives(2, &[("main.mind", &main_of(count, body))]);
    gives(
        2,
        &[("main.mind", &main_of(&format!("{count}{second}"), body))],
    );
}

#[test]
fn a_builtin_function_has_the_answer_that_it_has_without_the_enum() {
    let refusal = |head: &str| {
        let found = status(&[("main.mind", &main_of(head, "return max(3, 4);"))])?;
        found.err().map(|text| text.contains("mind.max"))
    };
    let alone = refusal("");
    for head in [
        "enum Op { max, min, }\n",
        "enum Op { max, min, }\nenum Oq { max, add, }\n",
    ] {
        assert_eq!(refusal(head), alone, "{head}");
    }
    let body = "let e: Op = max(3); return match e { Op::max(v) => v, Op::min => 9, };";
    gives(
        3,
        &[("main.mind", &main_of("enum Op { max(i64), min, }\n", body))],
    );
}

#[test]
fn a_unit_variant_of_one_enum_is_a_value() {
    let head = format!("enum A {{ Y, X, }}\n{FUNCTION}");
    let body = "let e: A = X; return match e { A::Y => 0, A::X => 1, };";
    gives(1, &[("main.mind", &main_of(&head, body))]);
    let body = "let e: A = A::X; if e == X { return 1; } return 0;";
    gives(1, &[("main.mind", &main_of(&head, body))]);
    gives(43, &[("main.mind", &main_of(&head, "return X(3);"))]);
}

/// The build refuses `text` with `code`; it does not make a program and does not stop halfway.
fn refused(code: &str, text: &str) {
    if let Some(found) = status(&[("main.mind", text)]) {
        let report = found.expect_err(text);
        assert!(report.contains(code), "{text}\n{report}");
    }
}

#[test]
fn a_number_is_no_enum() {
    let head = format!("enum A {{ Y, X, }}\n{FUNCTION}");
    let body = "let e: A = X(3); return match e { A::Y => 0, A::X => 1, };";
    refused("E::X(..)", &main_of(&head, body));
}

#[test]
fn a_call_of_a_binding_is_reported() {
    for head in [ENUM.to_string(), format!("{ENUM}{OTHER}")] {
        refused("E2012", &main_of(&head, "let X = 5; return X(1);"));
        refused(
            "E2012",
            &main_of(&head, "for X in 0..2 { let r = X(1); } return 0;"),
        );
        refused(
            "E2012",
            &main_of(
                &format!("{head}fn f(X: i64) -> i64 {{ return X(1); }}\n"),
                "return f(2);",
            ),
        );
        refused(
            "error",
            &main_of(&format!("{head}const X: i64 = 5;\n"), "return X(1);"),
        );
        refused(
            "error",
            &main_of(&format!("{head}struct X {{ a: i64, }}\n"), "return X(1);"),
        );
        refused(
            "error",
            &main_of(&format!("{head}type X = i64;\n"), "return X(1);"),
        );
    }
}

#[test]
fn a_variant_with_named_fields_needs_its_enum() {
    let head = "enum A { X { a: i64 }, Y, }\nenum B { X { a: i64 }, Z, }\n";
    let value = "let e: A = X { a: 5 }; return match e { A::X { a } => a, A::Y => 9, };";
    let pattern = "let e: A = A::X { a: 5 }; return match e { X { a } => a, A::Y => 9, };";
    for body in [value, pattern] {
        refused("E2002", &main_of(head, body));
        refused("E2002", &main_of("enum A { X { a: i64 }, Y, }\n", body));
    }
}
