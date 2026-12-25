// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a module reads of the declarations of another module.
//!
//! Before: a type alias of a third module in an imported signature was read as `i64`; a function
//! with the name of a function of an unimported std module lost its declared types; a constant
//! that two modules give two values was unknown also when it was written with its module; and two
//! files of one module path that give one function name failed only in the linker. A constant with
//! one value in two modules was unknown to a build also when written with its module, and
//! `mindc test` did not know an import alias.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test imported_declarations_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};

#[test]
fn an_imported_function_keeps_its_result_type_beside_a_std_function_of_its_name() {
    assert_both(
        "unsigned_run",
        "import lib_a;\nfn score() -> i64 {\n    let r: i64 = if run(1) > 5 { 1 } else { 0 };\n    \
         r\n}\n",
        &[(
            "lib_a",
            "pub fn run(a: i64) -> u64 {\n    return (0 - a) as u64;\n}\n",
        )],
        1,
    );
}

#[test]
fn a_signature_with_an_alias_of_a_third_module_has_its_scalar_type() {
    assert_both(
        "alias_integers",
        "import lib_a;\nfn score() -> i64 {\n    \
         let r: i64 = if lib_a.h() > 5 { 100 } else { 0 };\n    \
         let s: i64 = if 5 < lib_a.h() { 10 } else { 0 };\n    \
         let half: i64 = (lib_a.h() / 2) as i64;\n    \
         let d: i64 = if half == 4611686018427387904 { 1 } else { 0 };\n    \
         let q: i64 = ((lib_a.b() + 11) / 2) as i64;\n    r + s + d + q\n}\n",
        &[
            ("types", "pub type Hash = u64\npub type Byte = u8\n"),
            (
                "lib_a",
                "import types;\npub fn h() -> types.Hash {\n    \
                 let a: types.Hash = 9223372036854775807;\n    return a + 1;\n}\n\
                 pub fn b() -> types.Byte {\n    return 255;\n}\n",
            ),
        ],
        116,
    );
}

#[test]
fn a_float_alias_of_a_third_module_is_a_float_in_the_signature() {
    assert_both(
        "alias_float",
        "import lib_a;\nfn score() -> i64 {\n    \
         let r: i64 = if lib_a.half(5.0) == 2.5 { 1 } else { 0 };\n    r\n}\n",
        &[
            ("types", "pub type Real = f64\n"),
            (
                "lib_a",
                "import types;\npub fn half(x: types.Real) -> types.Real {\n    \
                 return x / 2.0;\n}\n",
            ),
        ],
        1,
    );
}

const LIMITS: &[(&str, &str)] = &[
    ("lib_a", "pub const LIMIT: i64 = 10;\n"),
    ("lib_b", "pub const LIMIT: i64 = 20;\n"),
];

#[test]
fn a_constant_with_two_values_is_read_by_the_module_that_is_written() {
    assert_both(
        "two_limits",
        "import lib_a;\nimport lib_b;\nfn score() -> i64 {\n    lib_a.LIMIT + lib_b.LIMIT\n}\n",
        LIMITS,
        30,
    );
}

#[test]
fn a_bare_constant_with_two_values_stays_refused() {
    assert_refused(
        "bare_limit",
        "import lib_a;\nimport lib_b;\nfn score() -> i64 {\n    LIMIT\n}\n",
        LIMITS,
        &["E2002", "LIMIT"],
    );
}

#[test]
fn two_files_of_one_module_path_with_one_function_name_are_refused() {
    assert_refused(
        "one_path_two_files",
        "import a;\nfn score() -> i64 {\n    a.v()\n}\n",
        &[
            ("a", "pub fn v() -> i64 {\n    return 1;\n}\n"),
            ("a/mod", "pub fn v() -> i64 {\n    return 2;\n}\n"),
        ],
        &["both give the function `v`"],
    );
}

#[test]
fn a_folder_module_alone_is_the_module_of_its_folder() {
    assert_both(
        "folder_module",
        "import a;\nfn score() -> i64 {\n    a.v()\n}\n",
        &[("a/mod", "pub fn v() -> i64 {\n    return 2;\n}\n")],
        2,
    );
}

const ONE_VALUE: &[(&str, &str)] = &[
    ("aa", "pub const K: i64 = 7;\n"),
    ("bb", "pub const K: i64 = 7;\n"),
];

const ALIASED: (&str, &str) = (
    "limits",
    "pub const K: i64 = 7;\npub fn f() -> i64 {\n    return 9;\n}\n",
);

#[test]
fn a_constant_with_one_value_in_two_modules_is_read_by_the_module_that_is_written() {
    assert_both(
        "one_value_two_modules",
        "import aa;\nimport bb;\nfn score() -> i64 {\n    aa.K + bb.K\n}\n",
        ONE_VALUE,
        14,
    );
}

#[test]
fn a_bare_constant_with_one_value_in_two_modules_stays_refused() {
    assert_refused(
        "bare_one_value",
        "import aa;\nimport bb;\nfn score() -> i64 {\n    K\n}\n",
        ONE_VALUE,
        &["E2002", "K"],
    );
}

#[test]
fn a_written_constant_with_two_values_is_read_in_a_const_a_field_and_a_comparison() {
    assert_both(
        "two_values_places",
        "import lib_a;\nimport lib_b;\nstruct S { v: i64 }\nconst D: i64 = lib_a.K + 1;\n\
         fn score() -> i64 {\n    let s: S = S { v: lib_b.K };\n    let x: f64 = lib_a.R * 2.0;\n    \
         let f: i64 = if x == 5.0 { 1 } else { 0 };\n    \
         let u: i64 = if lib_a.BIG > 5 { 1 } else { 0 };\n    D + s.v + f + u\n}\n",
        &[
            (
                "lib_a",
                "pub const K: i64 = 7;\npub const R: f64 = 2.5;\n\
                 pub const BIG: u64 = 18446744073709551615;\n",
            ),
            (
                "lib_b",
                "pub const K: i64 = 9;\npub const R: f64 = 9.5;\npub const BIG: u64 = 3;\n",
            ),
        ],
        19,
    );
}

#[test]
fn an_import_alias_names_the_constant_and_the_function_of_its_module() {
    assert_both(
        "import_alias",
        "import limits as lim;\nimport mid;\nfn score() -> i64 {\n    \
         lim.K + lim.f() + mid.g()\n}\n",
        &[
            ALIASED,
            (
                "mid",
                "import limits as inner;\npub fn g() -> i64 {\n    return inner::K;\n}\n",
            ),
        ],
        23,
    );
}

#[test]
fn an_alias_that_is_the_name_of_another_module_names_the_one_that_has_the_member() {
    assert_both(
        "alias_of_a_module_name",
        "import limits as other;\nimport other;\nfn score() -> i64 {\n    other.K\n}\n",
        &[
            ALIASED,
            ("other", "pub fn h() -> i64 {\n    return 1;\n}\n"),
        ],
        7,
    );
}
