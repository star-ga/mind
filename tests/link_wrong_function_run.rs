// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call runs the function that the program names, in the build and in `mindc test`.
//!
//! Three programs ran another function and said nothing. `mid.f()` ran a private function of a
//! module that `mid` only imports, in place of the std function that `mid` gives on by
//! `pub import`. And `mindc test` ran a function of the program where the build ran std.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test link_wrong_function_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build};

/// `alpha` keeps a function of the name of a std function to itself.
const ALPHA: &str = "fn big_digit(c: i64, base: i64) -> i64 { return 99; }
pub fn g() -> i64 { return 1; }
";
/// `mid` uses `alpha` and gives the names of std on.
const MID: &str = "import alpha;
pub import std.bignum_text;
pub fn z() -> i64 { return alpha.g(); }
";
const QUALIFIED: &str = "import mid;\nfn score() -> i64 {\n    return mid.big_digit(55, 10);\n}\n";

/// Mutant: `Walk::behind` asks all imports before what the module gives on.
#[test]
fn a_name_that_a_module_gives_on_wins_over_one_that_it_only_imports() {
    let direct: Modules = &[("alpha", ALPHA), ("mid", MID)];
    assert_both("link_given", QUALIFIED, direct, 7);
    let far = "pub import std.bignum_text;\n";
    let mid = "import alpha;\npub import far;\npub fn z() -> i64 { return alpha.g(); }\n";
    let deep: Modules = &[("alpha", ALPHA), ("far", far), ("mid", mid)];
    assert_both("link_given_far", QUALIFIED, deep, 7);
    let one = "fn big_digit(c: i64) -> i64 { return 99; }\npub fn g() -> i64 { return 1; }\n";
    let other: Modules = &[("alpha", one), ("mid", MID)];
    assert_both("link_given_arity", QUALIFIED, other, 7);
}

/// Right neighbour: a module that gives nothing on still reaches the one function behind it.
/// Mutant: `Walk::behind` answers only for what is given on.
#[test]
fn a_name_that_is_only_imported_is_still_reached() {
    let modules: Modules = &[
        ("beta", "pub fn seven() -> i64 { return 7; }\n"),
        ("mid", "import beta;\npub fn z() -> i64 { return 1; }\n"),
    ];
    let main = "import mid;\nfn score() -> i64 {\n    return mid.seven();\n}\n";
    assert_both("link_behind", main, modules, 7);
}

/// Mutant: `private_calls` gives the calls of functions without `pub` alone.
#[test]
fn the_test_runner_runs_std_where_the_build_does() {
    let digit = "import a;\nimport std.bignum_text;\nfn score() -> i64 {\n    \
                 return big_digit(55, 10);\n}\n";
    let private = "fn big_digit(c: i64, base: i64) -> i64 { return 99; }\n";
    assert_both("link_std_private", digit, &[("a", private)], 7);
    let public = "pub fn helper() -> i64 { return 1; }\n\
                  pub fn big_digit(c: i64, base: i64) -> i64 { return 99; }\n";
    let item = digit.replace("import a;", "use a.helper;");
    assert_both("link_std_item", &item, &[("a", public)], 7);
    let linked = "import std.bignum_text;\npub fn f() -> i64 { return big_digit(55, 10); }\n";
    let main = "use b.helper;\nimport a;\nfn score() -> i64 {\n    return a.f() * helper();\n}\n";
    assert_both("link_std_linked", main, &[("a", linked), ("b", public)], 7);
}

/// The std modules that need no import: a `pub` function of a module that `use` does not bring
/// stands aside for them too. Mutant: the same as above.
#[test]
fn the_test_runner_runs_the_container_of_std_where_the_build_does() {
    let forms = [
        (
            "vec",
            "let mut v = vec_new();\n    v = vec_push(v, 5);\n    return vec_len(v) * 7;",
        ),
        ("string", "let s = \"abcdefg\";\n    return string_len(s);"),
        (
            "map",
            "let mut m = map_new();\n    m = map_insert(m, 3, 4);\n    return map_len(m) * 7;",
        ),
    ];
    for (module, body) in forms {
        let a = format!(
            "pub fn helper() -> i64 {{ return 1; }}\n\
             pub fn {module}_len(v: i64) -> i64 {{ return 99; }}\n"
        );
        let main =
            format!("use a.helper;\nimport std.{module};\nfn score() -> i64 {{\n    {body}\n}}\n");
        assert_both(&format!("link_std_{module}"), &main, &[("a", &a)], 7);
    }
}

/// Right neighbours: an import of the whole module brings its function, and both engines run it.
/// Mutant: `private_calls` takes each std module of the name, not the one that the call means.
#[test]
fn a_whole_import_keeps_the_function_of_the_program() {
    let public = "pub fn big_digit(c: i64, base: i64) -> i64 { return 99; }\n";
    let main = "import a;\nimport std.bignum_text;\nfn score() -> i64 {\n    \
                return big_digit(55, 10);\n}\n";
    assert_both("link_program_whole", main, &[("a", public)], 99);
}

const LEN: &str = "pub fn string_len(s: string) -> i64 { return 200; }\n";
const SCORE_LEN: &str = "fn score() -> i64 { return string_len(\"abcd\"); }\n";

/// A bare name that an imported module gives on is a `pub` name of that module for its reader:
/// it stands before std, however it is given on. Mutant: `Walk::candidates` counts only what the
/// imported modules declare.
#[test]
fn a_bare_name_that_an_import_gives_on_stands_before_std() {
    let near = "pub import a;\npub fn g() -> i64 { return 1; }\n";
    let list = "import a;\nexport { string_len, g }\npub fn g() -> i64 { return 1; }\n";
    let far = "pub import far;\npub fn g() -> i64 { return 1; }\n";
    let forms: [(&str, &str, Modules); 5] = [
        ("near", "import mid;\n", &[("a", LEN), ("mid", near)]),
        ("list", "import mid;\n", &[("a", LEN), ("mid", list)]),
        (
            "far",
            "import mid;\n",
            &[("a", LEN), ("far", "pub import a;\n"), ("mid", far)],
        ),
        (
            "item",
            "use mid.string_len;\n",
            &[("a", LEN), ("mid", near)],
        ),
        (
            "beside",
            "import std.string;\nimport mid;\n",
            &[("a", LEN), ("mid", near)],
        ),
    ];
    for (name, imports, modules) in forms {
        let main = format!("{imports}{SCORE_LEN}");
        assert_both(&format!("link_bare_{name}"), &main, modules, 200);
    }
}

/// Right neighbours: what the module does not give on, or declares itself, is not touched.
/// Mutant: `Walk::given_on` keeps the functions without `pub`, or asks every import.
#[test]
fn a_bare_name_that_no_import_gives_on_means_std() {
    let near = "pub import a;\npub fn g() -> i64 { return 1; }\n";
    let plain = "import a;\npub fn g() -> i64 { return 1; }\n";
    let private = "fn string_len(s: string) -> i64 { return 200; }\n\
                   pub fn h() -> i64 { return 1; }\n";
    let forms: [(&str, &str, Modules); 4] = [
        ("plain", "import mid;\n", &[("a", LEN), ("mid", plain)]),
        ("private", "import mid;\n", &[("a", private), ("mid", near)]),
        ("other_item", "use mid.g;\n", &[("a", LEN), ("mid", near)]),
        ("unread", "", &[("a", LEN)]),
    ];
    for (name, imports, modules) in forms {
        let main = format!("{imports}{SCORE_LEN}");
        assert_both(&format!("link_std_{name}"), &main, modules, 4);
    }
    let own = format!("import mid;\nfn string_len(s: string) -> i64 {{ return 50; }}\n{SCORE_LEN}");
    assert_both("link_own", &own, &[("a", LEN), ("mid", near)], 50);
}

/// A std function that an import gives on stands before one of a module that gives nothing. The
/// build alone: `mindc test` refuses these names in its entry (E2003).
/// Mutant: `Walk::candidates` counts only the std modules that the file imports itself.
#[test]
fn a_std_function_that_an_import_gives_on_is_the_one_that_runs() {
    let main = "import mid;\nfn score() -> i64 { return big_digit(55, 10); }\n";
    let dot = "import mid;\nfn score() -> i64 { return mid.big_digit(55, 10); }\n";
    let public = "pub fn big_digit(c: i64, base: i64) -> i64 { return 99; }\n";
    let both = "pub import alpha;\npub import std.bignum_text;\npub fn z() -> i64 { return 1; }\n";
    let only = "pub import std.bignum_text;\npub fn z() -> i64 { return 1; }\n";
    let beside = "import alpha;\npub import std.bignum_text;\npub fn z() -> i64 { return 1; }\n";
    assert_build("link_std_given", main, &[("mid", only)], 7);
    assert_build(
        "link_std_beside",
        main,
        &[("alpha", public), ("mid", beside)],
        7,
    );
    assert_build("link_std_kept", main, &[("alpha", ALPHA), ("mid", both)], 7);
    assert_build(
        "link_std_kept_dot",
        dot,
        &[("alpha", ALPHA), ("mid", both)],
        7,
    );
}

/// `mindc test` keeps the element of `v.push(x)` on a vector of std, as the build does: it ran the
/// function of std and lost the new record. Mutant: `is_append` knows no `push` of a `Vec`.
#[test]
fn the_test_runner_keeps_a_push_on_a_vector_of_std() {
    let modules: Modules = &[("a", "pub fn helper() -> i64 { return 0; }\n")];
    let head = "import a;\nimport std.vec;\n";
    let twice = "    let mut v = vec_new();\n    v.push(3);\n    v.push(4);\n";
    let sum = "    return vec_get(v, 0) * 10 + vec_get(v, 1) + v.len();\n";
    let main = format!("{head}fn score() -> i64 {{\n{twice}{sum}}}\n");
    assert_both("link_push", &main, modules, 36);
    let looped = "    let mut v = vec_new();\n    let mut i = 0;\n    while i < 9 {\n        \
                  v.push(i * i);\n        i = i + 1;\n    }\n    return vec_get(v, 8) + vec_len(v);\n";
    let main = format!("{head}fn score() -> i64 {{\n{looped}}}\n");
    assert_both("link_push_loop", &main, modules, 73);
    let field = "    let mut b = Bag { v: vec_new() };\n    b.v.push(7);\n    b.v.push(8);\n    \
                 return vec_len(b.v) * 10 + vec_get(b.v, 1);\n";
    let main = format!("{head}struct Bag {{ v: Vec }}\nfn score() -> i64 {{\n{field}}}\n");
    assert_both("link_push_field", &main, modules, 28);
}

/// A module that is not the entry sees what its imports give on too. Mutant:
/// `bind_bare_imported_calls` binds only what an import declares.
#[test]
fn a_linked_module_calls_what_its_import_gives_on() {
    let main = "import b;\nfn score() -> i64 { return b.k(); }\n";
    let seven = "pub fn seven() -> i64 { return 7; }\n";
    let b = "import mid;\npub fn k() -> i64 { return seven(); }\n";
    let modules: Modules = &[("a", seven), ("b", b), ("mid", "pub import a;\n")];
    assert_both("link_given_linked", main, modules, 7);
    let b = "import mid;\npub fn k() -> i64 { return big_digit(55, 10); }\n";
    let modules: Modules = &[("b", b), ("mid", "pub import std.bignum_text;\n")];
    assert_both("link_std_given_linked", main, modules, 7);
}
