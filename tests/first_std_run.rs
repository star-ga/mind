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
    Modules, assert_both, assert_both_true, assert_build, assert_native_equal_or_refused,
    assert_refused, check, eval_passes,
};

/// The words of the refusal of the one function of std that no back end has.
const NO_CLOCK: [&str; 3] = [
    "E2003",
    "`now_ns` of `std.time` is in no build",
    "hio_now_unix()",
];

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

/// The same with a program of two files: `mindc test` reads std by the imports of each file.
#[test]
fn a_function_of_std_has_one_meaning_in_each_file_of_a_program() {
    const FREED: &str = "let a: Vec = vec_push(vec_new(), 4); let b: Vec = a; CALL; \
                         return vec_len(a) + vec_len(b) + 1;";
    const ZEROED: &str = "let at: i64 = vec_zeroed(3); if vec_zeroed(0) == 0 && \
                          __mind_load_i64(at + 16) == 0 { return 1; } return 0;";
    let freed = |call: &str| FREED.replace("CALL", call);
    let of_main = |imports: &str, body: &str| {
        let main = format!("import util;\n{imports}fn score() -> i64 {{ {body} }}\n");
        (main, "pub fn k() -> i64 { return 1; }\n".to_string())
    };
    let of_module = |body: &str| {
        let util = format!("import std.vec;\npub fn u() -> i64 {{ {body} }}\n");
        let main = "import util;\nfn score() -> i64 { return u(); }\n";
        (main.to_string(), util)
    };
    let vec = "import std.vec;\n";
    let drops = "import std.vec;\npub fn drop_it(v: Vec) -> i64 { return vec_free(v); }\n";
    for (name, (main, util)) in [
        ("main", of_main(vec, &freed("vec_free(a)"))),
        ("main_by_module", of_main(vec, &freed("vec.vec_free(a)"))),
        ("main_no_import", of_main("", &freed("vec_free(a)"))),
        ("module", of_module(&freed("vec_free(a)"))),
        ("module_by_module", of_module(&freed("std.vec.vec_free(a)"))),
        (
            "through_a_module",
            (of_main(vec, &freed("drop_it(a)")).0, drops.to_string()),
        ),
        ("zeroed_main", of_main(vec, ZEROED)),
        ("zeroed_module", of_module(ZEROED)),
    ] {
        let stem = format!("first_two_files_{name}");
        let modules = &[("util", util.as_str())];
        assert_eq!(check(&stem, &main, modules).0, 0, "{stem}: check");
        assert_both_true(&stem, &main, modules);
    }
}

/// `check` and the build refuse `main` with `words`, and no tool behind them says a word.
fn refused_by_name(stem: &str, main: &str, modules: Modules, words: &[&str]) {
    let (status, said) = check(stem, main, modules);
    assert_ne!(status, 0, "{stem}: check takes it\n{main}");
    for word in words {
        assert!(said.contains(word), "{stem}: {word:?} is absent\n{said}");
    }
    assert_refused(stem, main, modules, words);
    let (ok, log) = eval_passes(stem, main, modules, 1);
    assert!(!ok, "{stem}: mindc test takes it\n{log}");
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
            &[],
            &["E2003", &said, &of],
        );
    }
}

/// The one function of std that calls a symbol of no back end: a call is refused by its name, in
/// check and in each build, with the form to write.
#[test]
fn a_function_of_std_that_no_back_end_has_is_refused_in_check() {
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
        refused_by_name(&format!("first_clock_{name}"), main, &[], &NO_CLOCK);
    }
}

/// A file that imports `std.time` means the function of std by the bare name, also when a function
/// of the program that no import of the file gives has that name.
#[test]
fn a_function_that_no_import_gives_does_not_stand_in_for_the_one_of_std() {
    const CALL: &str = "pub fn b() -> i64 { return now_ns(); }";
    const OWN: &str = "pub fn now_ns() -> i64 { return 1; }\n";
    const KEPT: &str = "fn now_ns() -> i64 { return 1; }\n";
    let main = "import other;\nfn score() -> i64 { return b(); }\n";
    let of_main = format!("{main}{KEPT}");
    let with = |imports: &str| format!("{imports}{CALL}\n");
    let time = with("import std.time;\n");
    let behind = with("import mid;\n");
    let private = with("import std.time;\nimport util;\n");
    let item = with("import std.time;\nimport util.a;\n");
    let word = "import mid;\npub fn b() -> i64 { return mid.now_ns(); }\n";
    let a = "pub fn a() -> i64 { return 2; }\n";
    let (two, kept) = (format!("{OWN}{a}"), format!("{KEPT}{a}"));
    let gives = "pub import std.time;\n";
    let both = format!("import util;\n{main}");
    let uses = format!("import std.time;\n{a}");
    let rows: [(&str, &str, Modules); 8] = [
        ("behind_a_word", main, &[("mid", &uses), ("other", word)]),
        ("private_of_main", &of_main, &[("other", &time)]),
        (
            "public_not_imported",
            &both,
            &[("util", &two), ("other", &time)],
        ),
        (
            "private_of_an_import",
            main,
            &[("util", &kept), ("other", &private)],
        ),
        ("other_item", main, &[("util", &two), ("other", &item)]),
        ("given_on", &of_main, &[("mid", gives), ("other", &behind)]),
        (
            "given_on_by_word",
            &of_main,
            &[("mid", gives), ("other", word)],
        ),
        (
            "given_on_beside_own",
            &both,
            &[("util", OWN), ("mid", gives), ("other", &behind)],
        ),
    ];
    for (name, main, modules) in rows {
        refused_by_name(&format!("first_clock_{name}"), main, modules, &NO_CLOCK);
    }
}

/// The twins: an import gives the function of the program, so the call means that one, beside an
/// import of `std.time` too.
#[test]
fn a_function_that_an_import_gives_stands_before_the_one_of_std() {
    const CALL: &str = "pub fn b() -> i64 { return now_ns(); }";
    const OWN: &str = "pub fn now_ns() -> i64 { return 1; }\n";
    const KEPT: &str = "fn now_ns() -> i64 { return 1; }\n";
    let main = "import other;\nfn score() -> i64 { return b(); }\n";
    let with = |imports: &str| format!("import std.time;\n{imports}{CALL}\n");
    let whole = with("import util;\n");
    let passed = with("import mid;\n");
    let item = with("use util.now_ns;\n");
    let word = "import std.time;\nimport util as u;\npub fn b() -> i64 { return u.now_ns(); }\n";
    let rows: [(&str, Modules); 4] = [
        ("imported", &[("util", OWN), ("other", &whole)]),
        (
            "passed_on",
            &[
                ("util", OWN),
                ("mid", "pub import util;\n"),
                ("other", &passed),
            ],
        ),
        ("item", &[("util", KEPT), ("other", &item)]),
        ("word", &[("util", OWN), ("other", word)]),
    ];
    for (name, modules) in rows {
        let stem = format!("first_clock_own_{name}");
        let (status, said) = check(&stem, main, modules);
        assert_eq!(status, 0, "{stem}:\n{said}");
        assert_both_true(&stem, main, modules);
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

/// A project whose own file has a function with a name that the runtime has now: a bare call in
/// another file means that function, as before, also beside an import of `std.vec` and when the
/// function has no `pub`. A name that the runtime had before is the one of std then.
#[test]
fn a_function_of_the_project_keeps_its_name_beside_the_one_of_std() {
    const OWN: &str = "PUB fn vec_free(v: i64) -> i64 { return v - 6; }\n\
                       PUB fn vec_zeroed(n: i64) -> i64 { return n + 1; }\n\
                       pub fn k() -> i64 { return vec_free(vec_zeroed(6)); }\n";
    const KEEPS: &str = "fn vec_free(v: i64) -> i64 { return 0; }\n\
                         fn vec_len(v: i64) -> i64 { return 77; }\n\
                         pub fn k() -> i64 { return vec_free(1) + vec_len(1); }\n";
    let (shown, kept) = (OWN.replace("PUB ", "pub "), OWN.replace("PUB ", ""));
    let both = "return vec_free(vec_zeroed(6));";
    let list = "let a: Vec = vec_push(vec_new(), 4); vec_free(a); return vec_len(a);";
    let vec = "import std.vec;\n";
    for (name, imports, body, util) in [
        ("alone", "", both, &*shown),
        ("beside_std", vec, both, &shown),
        ("private", "", both, &kept),
        ("private_beside_std", vec, both, &kept),
        // The list keeps its value, and `vec_len` is the one of std.
        ("private_keeps_the_list", vec, list, KEEPS),
    ] {
        let main = format!("import util;\n{imports}fn score() -> i64 {{ {body} }}\n");
        let stem = format!("first_project_{name}");
        assert_both(&stem, &main, &[("util", util)], 1);
    }
}

/// A method of a list means the function of the project with such a name too, whatever number of
/// values it takes, and `check` does not say that it means the one of std.
#[test]
fn a_method_with_a_late_name_means_the_function_of_the_project() {
    let k = "pub fn k() -> i64 { return 1; }\n";
    let private = format!("fn vec_free(v: i64) -> i64 {{ return 77; }}\n{k}");
    let more = "import std.vec;\npub fn vec_free(v: Vec, n: i64) -> i64 { return 74 + n; }\n";
    let zeroed = "import std.vec;\npub fn vec_zeroed(v: Vec) -> i64 { return 77; }\n";
    let own = "fn vec_free(v: Vec) -> i64 { return 77; }\n";
    for (name, own, call, util, want) in [
        (
            "shown",
            "",
            "free()",
            "pub fn vec_free(v: i64) -> i64 { return 77; }\n",
            82,
        ),
        ("private", "", "free()", &*private, 82),
        ("of_the_file", own, "free()", k, 82),
        ("more_values", "", "free(3)", more, 82),
        ("zeroed", "", "zeroed()", zeroed, 82),
        // The twin: a project without such a function has the one of std.
        ("of_std", "", "free()", k, 5),
    ] {
        let main = format!(
            "import util;\nimport std.vec;\n{own}fn score() -> i64 {{ \
             let a: Vec = vec_push(vec_new(), 4); return a.{call} + 5; }}\n"
        );
        let stem = format!("first_method_{name}");
        let (status, said) = check(&stem, &main, &[("util", util)]);
        assert_eq!(status, 0, "{stem}:\n{said}");
        assert!(!said.contains("means the method of std"), "{stem}:\n{said}");
        assert_both(&stem, &main, &[("util", util)], want);
    }
}

/// A constant of a file that means the function of std is refused by its name where the build
/// would give the call to a function of another file.
#[test]
fn a_constant_does_not_take_the_function_of_a_file_that_it_does_not_import() {
    let m = "import std.vec;\npub const Z: i64 = vec_zeroed(0);\n";
    let main = "import m;\nimport util;\nfn score() -> i64 { return m.Z + k(); }\n";
    for own in ["pub fn vec_zeroed", "fn vec_zeroed", "fn zeros"] {
        let util =
            format!("{own}(n: i64) -> i64 {{ return 77; }}\npub fn k() -> i64 {{ return 1; }}\n");
        let modules = &[("m", m), ("util", util.as_str())];
        let stem = format!("first_constant_{}", own.replace(' ', "_"));
        if own.ends_with("zeros") {
            assert_both(&stem, main, modules, 1);
        } else {
            let words = ["the constant `Z`", "`vec_zeroed`", "util"];
            assert_refused(&stem, main, modules, &words);
        }
    }
}
