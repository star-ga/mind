// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check`, the build and `mindc test` say the same about a member of an imported module.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        module_member_agreement_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_refused, check, eval_passes};

/// `check` accepts the program, and both engines give `expected`.
fn agreed(stem: &str, main: &str, modules: Modules, expected: i64) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    assert_both(stem, main, modules, expected);
}

/// The build refuses at `line` of the file, `check` accepts and `mindc test`, which keeps the
/// two functions apart, gives `meant`.
fn refused_at(stem: &str, main: &str, modules: Modules, line: u32, meant: i64) {
    let place = format!("main.mind:{line}:");
    let needles = &["imported_local_fn_collision", "`f`", place.as_str()];
    assert_refused(stem, main, modules, needles);
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
    let (ok, log) = eval_passes(stem, main, modules, meant);
    assert!(ok, "{stem}: mindc test must give {meant}:\n{log}");
}

const F: (&str, &str) = ("a", "pub fn f() -> i64 { return 2; }\n");
const DIR_FD: (&str, &str) = ("a", "pub fn is_dir_fd(x: i64) -> i64 { return 2; }\n");
const BLOCK: &str = "import a;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n";
const REFUSAL: &[&str] = &["imported_local_fn_collision", "`f`", "main.mind"];

#[test]
fn a_call_of_the_module_that_a_block_function_would_take_is_refused() {
    let called = format!("{BLOCK}fn score() -> i64 {{ return a.f(); }}");
    assert_refused("block_taken", &called, &[F], REFUSAL);
    let both = format!("{BLOCK}fn score() -> i64 {{ return a.f() * 10 + f(); }}");
    assert_refused("block_taken_both", &both, &[F], REFUSAL);
    let public = "import a;\nmodule inner {\n    pub fn f() -> i64 { return 1; }\n}\n\
                  fn score() -> i64 { return a.f(); }";
    assert_refused("block_taken_pub", public, &[F], REFUSAL);
    let runtime = "import a;\nmodule inner {\n    fn is_dir_fd(x: i64) -> i64 { return 1; }\n}\n\
                   fn score() -> i64 { return a.is_dir_fd(0) * 10 + is_dir_fd(0); }";
    let needles = &["imported_local_fn_collision", "`is_dir_fd`", "main.mind"];
    assert_refused("block_taken_runtime", runtime, &[DIR_FD], needles);
}

#[test]
fn a_block_function_that_no_call_of_the_module_reaches_stays() {
    let bare = format!("{BLOCK}fn score() -> i64 {{ return f(); }}");
    agreed("block_bare", &bare, &[F], 1);
    let unused = format!("{BLOCK}fn score() -> i64 {{ return 7; }}");
    agreed("block_unused", &unused, &[F], 7);
    // The two functions give one value: the call may reach either.
    let same = "import a;\nmodule inner {\n    fn f() -> i64 { return 2; }\n}\n\
                fn score() -> i64 { return a.f(); }";
    agreed("block_same_body", same, &[F], 2);
}

const A: (&str, &str) = ("a", "pub const M: i64 = 4;\n");
const B: (&str, &str) = ("b", "pub const M: i64 = 11;\n");

#[test]
fn a_constant_of_the_written_module_is_read_by_all_three() {
    let both = "import a;\nimport b;\nfn score() -> i64 { return a.M * 10 + b.M; }";
    agreed("two_constants_one_name", both, &[A, B], 51);
    let one = "import a;\nimport b;\nfn score() -> i64 { return a.M; }";
    agreed("two_constants_one_read", one, &[A, B], 4);
    let renamed = "import a as x;\nimport b;\nfn score() -> i64 { return x.M * 10 + b.M; }";
    agreed("two_constants_alias", renamed, &[A, B], 51);
    let own = "import a;\nimport b;\nconst M: i64 = 2;\n\
               fn score() -> i64 { return a.M * 10 + M; }";
    agreed("two_constants_and_an_own", own, &[A, B], 42);
}

#[test]
fn a_bare_name_of_two_constants_is_still_unknown() {
    let bare = "import a;\nimport b;\nfn score() -> i64 { return M; }";
    let (status, log) = check("two_constants_bare", bare, &[A, B]);
    assert!(status != 0 && log.contains("E2002"), "check\n{log}");
}

#[test]
fn a_function_that_the_module_gives_on_is_compared_too() {
    let mid = ("mid", "pub import a;\n");
    let main = "import mid;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n\
                fn score() -> i64 { return mid.f(); }";
    refused_at("block_given_on", main, &[F, mid], 3, 2);
}

// The function of the file, also one of a `module` block, comes before `use a.f`: release
// 0.10.6 and `mindc test` give 1.
#[test]
fn a_bare_call_beside_an_item_import_means_the_function_of_the_file() {
    let main = "use a.f;\nmodule inner {\n    fn f() -> i64 { return 1; }\n}\n\
                fn score() -> i64 { return f(); }";
    agreed("block_item_import", main, &[F], 1);
    let sibling = "use a.f;\nmodule inner {\n    fn f() -> i64 { return 1; }\n    \
                   pub fn g() -> i64 { return f(); }\n}\nfn score() -> i64 { return g(); }";
    agreed("block_item_sibling", sibling, &[F], 1);
    let recursion = "use a.f;\nmodule inner {\n    fn f(n: i64) -> i64 {\n        \
                     if n == 0 { return 1; }\n        return f(n - 1);\n    }\n}\n\
                     fn score() -> i64 { return f(3); }";
    let a = ("a", "pub fn f(n: i64) -> i64 { return 2; }\n");
    agreed("block_item_recursion", recursion, &[a], 1);
}

#[test]
fn one_type_name_with_two_meanings_makes_two_functions() {
    let a = (
        "a",
        "type T = u8;\npub fn f(x: i64) -> i64 { return (x as T) as i64; }\n",
    );
    let main = "import a;\ntype T = i64;\nmodule inner {\n    \
                fn f(x: i64) -> i64 { return (x as T) as i64; }\n}\n\
                fn score() -> i64 { return a.f(300); }";
    refused_at("block_type_name", main, &[a], 4, 44);
}

const GCD: &str = "fn f() -> i64 { let mut x: i64 = 48; let mut y: i64 = 18; \
                   while y != 0 { let t: i64 = y; y = x % y; x = t; } return x; }";

#[test]
fn one_text_with_a_loop_is_one_function() {
    let lib = format!("pub {GCD}\n");
    let main =
        format!("import a;\nmodule inner {{\n    {GCD}\n}}\nfn score() -> i64 {{ return a.f(); }}");
    agreed("block_same_loop", &main, &[("a", &lib)], 6);
}

#[test]
fn a_call_that_nothing_reaches_refuses_nothing() {
    let unused =
        format!("{BLOCK}fn dead() -> i64 {{ return a.f(); }}\nfn score() -> i64 {{ return f(); }}");
    agreed("block_unreached", &unused, &[F], 1);
    let never = format!("{BLOCK}fn score() -> i64 {{ if false {{ return a.f(); }} return f(); }}");
    agreed("block_never_run", &never, &[F], 1);
}
