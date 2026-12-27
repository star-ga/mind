// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record `String`, `Vec` or `Map` of the program keeps its own methods in a file that gets the
//! value through another file. The build took the function of std there and gave 2 for 42.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        own_type_behind_import_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, eval_passes};

const OWN: &str = "pub struct String { a: i64, b: i64 }\n\
                   pub fn mk() -> String { return String { a: 40, b: 2 }; }\n\
                   pub fn string_len(s: String) -> i64 { return s.a + s.b; }\n";
const GIVES: &str = "import b;\npub fn make() -> String { return b.mk(); }\n";
const READS: &str = "import a;\nfn score() -> i64 {\n    let s: String = a.make();\n    \
                     return s.len();\n}";

/// The report of a test whose assert has another value; a program that stops has another text.
const OTHER_VALUE: &str = "---- main::parity ----\nscore\n";

/// The build gives 42. `mindc test` gives 42 too or stops at what it can not run, as in 0.10.6: it
/// never has another value.
fn gives_42(stem: &str, main: &str, modules: Modules) {
    assert_build(stem, main, modules, 42);
    let (passed, log) = eval_passes(stem, main, modules, 42);
    assert!(passed || !log.contains(OTHER_VALUE), "{stem}: {log}");
}

#[test]
fn a_string_of_the_program_keeps_its_method_behind_a_second_file() {
    let modules: Modules = &[("a", GIVES), ("b", OWN)];
    gives_42("own_string_behind", READS, modules);
    gives_42(
        "own_string_behind_no_type",
        &READS.replace(": String", ""),
        modules,
    );
    let parameter = "import a;\nfn size(s: String) -> i64 { return s.len(); }\n\
                     fn score() -> i64 { return size(a.make()); }";
    gives_42("own_string_behind_parameter", parameter, modules);
}

#[test]
fn a_string_with_one_field_is_not_read_behind_its_end() {
    let one = "pub struct String { a: i64 }\npub fn mk() -> String { return String { a: 42 }; }\n\
               pub fn string_len(s: String) -> i64 { return s.a; }\n";
    gives_42("own_string_one_field", READS, &[("a", GIVES), ("b", one)]);
}

#[test]
fn a_list_and_a_map_of_the_program_keep_their_methods_too() {
    for (name, function) in [("Vec", "vec_len"), ("Map", "map_len")] {
        let of = |text: &str| text.replace("String", name).replace("string_len", function);
        let stem = format!("own_{function}_behind");
        gives_42(&stem, &of(READS), &[("a", &of(GIVES)), ("b", &of(OWN))]);
    }
}

#[test]
fn a_type_that_the_file_sees_is_as_before() {
    let public = GIVES.replace("import b", "pub import b");
    assert_both(
        "own_string_given_on",
        READS,
        &[("a", &public), ("b", OWN)],
        42,
    );
    let direct = format!("import b;\n{READS}");
    // The words that `gives_42` looks for are the ones of a wrong value.
    let (passed, log) = eval_passes("own_string_wrong", &direct, &[("a", GIVES), ("b", OWN)], 43);
    assert!(!passed && log.contains(OTHER_VALUE), "{log}");
    assert_both(
        "own_string_direct",
        &direct,
        &[("a", GIVES), ("b", OWN)],
        42,
    );
    let field = "pub struct String { len: i64, addr: i64 }\n\
                 pub fn mk() -> String { return String { len: 42, addr: 1 }; }\n";
    let read = READS.replace("s.len()", "s.len");
    assert_both("own_string_field", &read, &[("a", GIVES), ("b", field)], 42);
}

/// Which function a call means follows from the declarations, never from what a body does.
// Mutant: the equality of two exported functions compares `read_only_params` too.
#[test]
fn a_body_that_hands_the_string_on_changes_no_call() {
    let hands_on = OWN.replace("{ return s.a", "{ let u: String = s; return u.a");
    assert_ne!(hands_on, OWN);
    let modules: Modules = &[("a", GIVES), ("b", &hands_on)];
    gives_42("own_string_handed_on", READS, modules);
}

/// The imports are followed however far, and files that import each other end the walk.
#[test]
fn a_type_behind_three_files_and_a_circle_is_found() {
    let far = "import c;\npub fn make() -> String { return c.pass(); }\n";
    let pass = "import a;\nimport b;\npub fn pass() -> String { return b.mk(); }\n";
    gives_42(
        "own_string_far",
        READS,
        &[("a", far), ("b", OWN), ("c", pass)],
    );
}

/// A file that imports std's module of the type means that type: std answers there.
#[test]
fn a_string_of_std_keeps_its_method_beside_a_type_behind_a_file() {
    let main = "import a;\nimport std.string;\nfn score() -> i64 {\n    \
                let s: String = string_push_byte(string_push_byte(string_new(), 65), 66);\n    \
                return s.len() + a.nought();\n}";
    let a = "import b;\npub fn nought() -> i64 { return b.string_len(b.mk()) - 42; }\n";
    // `mindc test` stops here: the program has two records of the name `String`.
    assert_build("std_string_beside_own", main, &[("a", a), ("b", OWN)], 2);
}
