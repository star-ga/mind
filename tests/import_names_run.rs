// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name of an imported module means: the `as` name of an import, one word that two imports
//! hold, and the functions that `#[bimap]` makes in two modules or inside `module NAME { .. }`.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test import_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both, assert_build, assert_wrong_program, eval_passes,
};

const TOOLS: (&str, &str) = (
    "tools",
    "pub fn f(x: i64) -> i64 { return x + 1; }\npub const K: i64 = 5;\n",
);

/// `mindc test` does not read the words of a std record: it stops by name. The build has the value.
fn assert_build_and_test_stop(stem: &str, main: &str, modules: Modules, expected: i64) {
    assert_build(stem, main, modules, expected);
    let (ok, log) = eval_passes(stem, main, modules, expected);
    let named = log.contains("unsupported: __mind_load_i64: expected an i64 argument");
    assert!(!ok && named, "{stem}: mindc test stops by name\n{log}");
}

#[test]
fn the_as_name_of_an_import_is_read_by_the_test_run() {
    let main = "import tools as l;\nfn score() -> i64 { return l.f(1) * 10 + l.K + l::f(l::K); }\n";
    assert_both("alias", main, &[TOOLS], 31);
}

#[test]
fn an_import_without_as_stays_as_it_was() {
    let main = "import tools;\nfn score() -> i64 { return tools.f(1) * 10 + tools.K; }\n";
    assert_both("plain", main, &[TOOLS], 25);
}

const LEFT: (&str, &str) = ("left", "pub fn f(x: i64) -> i64 { return x + 100; }\n");
const CODEC: (&str, &str) = (
    "codec",
    "pub fn f(x: i64) -> i64 { return x + 200; }\npub fn g() -> i64 { return 7; }\n",
);

#[test]
fn a_word_that_an_as_names_means_that_import() {
    let main = "import left as codec;\nimport codec as new_codec;\n\
                fn score() -> i64 { return codec.f(1); }\n";
    assert_both("renamed", main, &[LEFT, CODEC], 101);
    let swapped = "import codec as new_codec;\nimport left as codec;\n\
                   fn score() -> i64 { return codec.f(1); }\n";
    assert_both("renamed_after", swapped, &[LEFT, CODEC], 101);
}

#[test]
fn the_other_name_of_the_same_modules_means_the_other_function() {
    let main = "import left as codec;\nimport codec as new_codec;\n\
                fn score() -> i64 { return new_codec.f(1); }\n";
    assert_both("new_name", main, &[LEFT, CODEC], 201);
}

#[test]
fn a_member_that_one_of_the_two_has_is_found_there() {
    let main = "import left as codec;\nimport codec as new_codec;\n\
                fn score() -> i64 { return codec.f(1) + codec.g(); }\n";
    assert_both("one_has_it", main, &[LEFT, CODEC], 108);
}

const A: (&str, &str) = (
    "a",
    "import std.string;\n#[bimap]\nconst STATUS = [(1, \"open\"), (2, \"shut\")]\n\
     pub fn a_n() -> i64 { return status_count(); }\n",
);
const B: (&str, &str) = (
    "b",
    "import std.string;\n#[bimap]\nconst STATUS = [(1, \"new\"), (2, \"old\"), (3, \"gone\")]\n\
     pub fn b_n() -> i64 { return status_count() * 10 + status_from_str(\"old\"); }\n",
);

#[test]
fn two_modules_with_a_table_of_one_name_each_read_their_own() {
    let main = "import a;\nimport b;\nfn score() -> i64 { return a.a_n() * 100 + b.b_n(); }\n";
    assert_build_and_test_stop("two_tables", main, &[A, B], 232);
}

#[test]
fn a_table_of_one_module_is_still_called_from_outside() {
    let main = "import a;\nfn score() -> i64 { return a.status_count() + status_count(); }\n";
    assert_both("one_table", main, &[A], 4);
}

#[test]
fn a_derive_inside_a_module_block_is_made() {
    let main = "import std.string;\nmodule money {\n    #[bimap]\n    enum Currency { AUD, JPY, USD }\n\
                \x20   #[bimap]\n    const STATUS = [(1, \"a\"), (2, \"b\")]\n}\n\
                fn score() -> i64 { return currency_count() * 10 + currency_from_str(\"JPY\") * 5 \
                + status_count(); }\n";
    assert_build_and_test_stop("in_module", main, &[], 37);
}

#[test]
fn a_function_inside_a_module_block_collides_with_a_derived_name() {
    let main = "import std.string;\nmodule money {\n    fn currency_count() -> i64 { return 99; }\n}\n\
                #[bimap]\nenum Currency { AUD, JPY, USD }\n\
                fn score() -> i64 { return currency_count(); }\n";
    assert_wrong_program("collides", main, &[], "E2021");
}
