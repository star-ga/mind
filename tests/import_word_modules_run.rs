// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which module a word of an import names: a name that a module passes on, and one word that
//! two imports hold.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        import_word_modules_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, eval_passes};

const PRIVATE: (&str, &str) = (
    "a",
    "fn big_digit(c: i64, base: i64) -> i64 { return 99; }\npub fn h() -> i64 { return 1; }\n",
);
const PUBLIC: (&str, &str) = (
    "a",
    "pub fn big_digit(c: i64, base: i64) -> i64 { return 99; }\n",
);
/// `mid` passes `a` on, or only reads it. It passes the std module on in both.
const PASSES: (&str, &str) = ("mid", "pub import a;\npub import std.bignum_text;\n");
const READS: (&str, &str) = ("mid", "import a;\npub import std.bignum_text;\n");

#[test]
fn a_std_function_that_is_passed_on_is_the_one_in_sight() {
    let bare = "import mid;\nfn score() -> i64 { return big_digit(55, 10); }";
    let dot = "import mid;\nfn score() -> i64 { return mid.big_digit(55, 10); }";
    let renamed = "import mid as m;\nfn score() -> i64 { return m.big_digit(55, 10); }";
    assert_both("given_private", bare, &[PRIVATE, PASSES], 7);
    assert_both("given_private_dot", dot, &[PRIVATE, PASSES], 7);
    assert_both("given_private_alias", renamed, &[PRIVATE, PASSES], 7);
    assert_both("given_unread", bare, &[PUBLIC, READS], 7);
    assert_both("given_unread_private", bare, &[PRIVATE, READS], 7);
}

#[test]
fn a_name_of_the_file_stands_before_the_one_that_is_passed_on() {
    let own = "import mid;\nfn big_digit(c: i64, base: i64) -> i64 { return 4; }\n\
               fn score() -> i64 { return big_digit(55, 10); }";
    let local = "import mid;\nfn score() -> i64 { let big_digit: i64 = 5; return big_digit; }";
    assert_both("own_function", own, &[PRIVATE, PASSES], 4);
    assert_both("own_local", local, &[PRIVATE, PASSES], 5);
}

const HEAD: &str = "import limits as other;\nimport other;\n";
const LIMITS: (&str, &str) = (
    "limits",
    "pub const K: i64 = 7;\npub fn f() -> i64 { return 7; }\n",
);
const OTHER: (&str, &str) = (
    "other",
    "pub const K: i64 = 9;\npub fn f() -> i64 { return 9; }\n",
);
const NONE: (&str, &str) = ("other", "pub fn h() -> i64 { return 1; }\n");

/// `import other` is the word itself: it means that module, also beside `limits as other`.
#[test]
fn the_import_that_is_the_word_means_it_where_both_declare_the_member() {
    // No function in these two: two of one name that nothing calls would stop the link.
    let constants: Modules = &[
        ("limits", "pub const K: i64 = 7;\n"),
        ("other", "pub const K: i64 = 9;\n"),
    ];
    let cases = [
        ("two_constants", "other.K", constants),
        ("two_functions", "other.f()", &[LIMITS, OTHER]),
    ];
    for (stem, read, modules) in cases {
        let main = format!("{HEAD}fn score() -> i64 {{ return {read}; }}");
        assert_both(stem, &main, modules, 9);
    }
}

#[test]
fn a_word_of_two_modules_means_the_one_that_declares_the_member() {
    for (stem, read) in [("one_constant", "other.K"), ("one_function", "other.f()")] {
        let main = format!("{HEAD}fn score() -> i64 {{ return {read}; }}");
        assert_both(stem, &main, &[LIMITS, NONE], 7);
    }
}

#[test]
fn a_function_without_pub_does_not_make_the_word_name_two_modules() {
    let main = format!("{HEAD}fn score() -> i64 {{ return other.f(); }}");
    let quiet = ("limits", "fn f() -> i64 { return 7; }\n");
    let (passed, log) = eval_passes("quiet_function", &main, &[quiet, OTHER], 9);
    assert!(passed, "quiet_function: test\n{log}");
}

#[test]
fn a_std_module_under_the_word_of_a_module_leaves_the_word_to_the_module() {
    let main = "import std.map as other;\nimport other;\n\
                fn score() -> i64 { return other.map_new(); }";
    let module = ("other", "pub fn map_new() -> i64 { return 9; }\n");
    assert_both("std_under_a_module_word", main, &[module], 9);
}

#[test]
fn a_type_that_both_modules_declare_alike_is_read() {
    let main = format!("{HEAD}fn score() -> i64 {{ let s = other.S {{ a: 3 }}; return s.a; }}");
    let same = "pub struct S { a: i64 }\n";
    assert_both(
        "one_type_twice",
        &main,
        &[("limits", same), ("other", same)],
        3,
    );
}

/// `import geo.shapes;` holds `shapes` and not `geo`: a local `geo` with a field `shapes` is
/// read, also for a store.
#[test]
fn a_local_named_as_the_first_part_of_a_path_is_read() {
    let shapes = (
        "geo/shapes",
        "pub const K: i64 = 3;\npub fn f() -> i64 { return 4; }\n",
    );
    let of = |member: &str, read: &str| {
        format!(
            "import geo.shapes;\nstruct S {{ {member}: i64 }}\nstruct Geo {{ shapes: S }}\n{read}"
        )
    };
    let local = of(
        "K",
        "fn score() -> i64 { let geo = Geo { shapes: S { K: 9 } }; return geo.shapes.K; }",
    );
    assert_both("path_local", &local, &[shapes], 9);
    let param = of(
        "K",
        "fn rd(geo: Geo) -> i64 { return geo.shapes.K; }\n\
         fn score() -> i64 { return rd(Geo { shapes: S { K: 9 } }); }",
    );
    assert_both("path_param", &param, &[shapes], 9);
    let store = of(
        "K",
        "fn score() -> i64 { let mut geo = Geo { shapes: S { K: 9 } }; geo.shapes.K = 12; \
         return geo.shapes.K; }",
    );
    assert_both("path_store", &store, &[shapes], 12);
    let other = of(
        "z",
        "fn score() -> i64 { let geo = Geo { shapes: S { z: 9 } }; return geo.shapes.z; }",
    );
    assert_both("path_other_member", &other, &[shapes], 9);
}

/// `codec.f()` means `codec`, not `a.codec`, whose path only ends in the word.
#[test]
fn the_whole_path_stands_before_a_longer_one_with_the_same_end() {
    let main = "import a.codec;\nimport codec;\nfn score() -> i64 { return codec.f(); }";
    let modules = [
        ("codec", "pub fn f() -> i64 { return 1; }\n"),
        ("a/codec", "pub fn f() -> i64 { return 2; }\n"),
    ];
    assert_both("whole_before_end", main, &modules, 1);
}

/// Two constants write a call at one place: each means what it means in its own file.
#[test]
fn a_call_in_a_constant_means_what_its_own_file_means() {
    let main = "import x;\nimport a;\nfn score() -> i64 { return x.K * 10 + a.M; }";
    let own =
        "pub const M: i64 = string_len(\"abc\");\nfn string_len(s: string) -> i64 { return 40; }\n";
    let modules = [
        ("x", "pub const K: i64 = string_len(\"abc\");\n"),
        ("a", own),
    ];
    assert_build("constant_call_place", main, &modules, 70);
}
