// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What check takes of std is what a build has: each public function links, with one meaning in the
//! MLIR build and in `mindc test`, and a function that no build has is refused by its name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test first_std_run`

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
            "free_other_name",
            "import std.vec;\nfn score() -> i64 {\n let a: Vec = vec_push(vec_new(), 4);\n \
             let b: Vec = a;\n vec_free(a);\n if vec_len(a) + vec_len(b) + vec_cap(b) == 0 { \
             return 1; }\n return 0;\n}\n",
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
        assert_both_true(&stem, main, &[]);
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

/// The one function of std that calls a symbol of no back end: a call is refused by its name, in
/// check and in each build, with the form to write.
#[test]
fn a_function_of_std_that_no_back_end_has_is_refused_in_check() {
    let words = [
        "E2003",
        "`now_ns` of `std.time` is in no build",
        "hio_now_unix()",
    ];
    for (name, main) in [
        (
            "bare",
            "import std.time;\nfn score() -> i64 { return now_ns(); }\n",
        ),
        (
            "qualified",
            "import std.time;\nfn score() -> i64 { return time.now_ns(); }\n",
        ),
        ("no_import", "fn score() -> i64 { return now_ns(); }\n"),
        (
            "in_a_loop",
            "import std.time as c;\nfn score() -> i64 { let mut t: i64 = 0; while t == 0 { \
             t = c.now_ns(); } return t; }\n",
        ),
    ] {
        refused_by_name(&format!("first_clock_{name}"), main, &words);
    }
}

/// The twins: the form that the message names, an import alone, and functions of the program with
/// that name.
#[test]
fn the_clock_that_a_build_has_and_an_own_function_go_on() {
    for (name, main, modules) in [
        (
            "of_https_io",
            "import std.https_io;\nfn score() -> i64 { if hio_now_unix() > 1700000000 && \
             hio_now_mono_ms() > 0 { return 1; } return 0; }\n",
            &[][..],
        ),
        (
            "import_alone",
            "import std.time;\nfn score() -> i64 { return 1; }\n",
            &[],
        ),
        (
            "own",
            "fn now_ns() -> i64 { return 1; }\nfn score() -> i64 { return now_ns(); }\n",
            &[],
        ),
        (
            "of_the_project",
            "import util;\nfn score() -> i64 { return now_ns(); }\n",
            &[("util", "pub fn now_ns() -> i64 { return 1; }\n")],
        ),
    ] {
        let stem = format!("first_clock_{name}");
        let (status, said) = check(&stem, main, modules);
        assert_eq!(status, 0, "{stem}:\n{said}");
        assert_build(&stem, main, modules, 1);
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
