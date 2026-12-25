// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant in a part of a collection is judged by its value, `lib.K` is the constant of `lib`,
//! and a constant of a module that calls a built-in keeps it beside an own function of its name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_part_and_written_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both, assert_build, assert_refused, assert_wrong_program, check, eval_passes,
};

/// A part of a list, a map or a set takes a constant by its value too.
#[test]
fn a_constant_in_a_part_of_a_collection_is_judged_by_its_value() {
    let decls = "const BIG: i64 = 300;\nconst SEVEN: i64 = 7;\n";
    let fits = format!(
        "{decls}fn score() -> i64 {{\n    let mut v: array<u8> = [SEVEN];\n    v.push(SEVEN);\n    \
         let mut m: map<i64, u8> = {{1: SEVEN}};\n    m.insert(2, SEVEN);\n    \
         let mut s: set<u8> = {{SEVEN}};\n    s.add(SEVEN);\n    \
         if v[0] as i64 + v[1] as i64 + m.get(1) as i64 + m.get(2) as i64 == 28 {{ return 1; }}\n    \
         return 2;\n}}\n"
    );
    // `mindc test` runs no map literal, so this program is checked and built only.
    assert_build("const_part_fits", &fits, &[], 1);
    let (ok, log) = eval_passes("const_part_fits", &fits, &[], 1);
    assert!(!ok && log.contains("unsupported: map literal"), "{log}");
    // Known limit: `mindc test` runs the three lists and gives 44 for the constant 300, where it
    // should refuse them as `check` and the build do. It has no map and no set literal.
    for (at, (body, tested)) in [
        (
            "let mut v: array<u8> = [];\n    v.push(BIG);\n    return v[0] as i64;",
            true,
        ),
        (
            "let mut v: Vec<u8> = vec_new();\n    v = vec_push(v, BIG);\n    \
             return vec_get(v, 0) as i64;",
            true,
        ),
        ("let v: array<u8> = [BIG];\n    return v[0] as i64;", true),
        ("let m: map<i64, u8> = {1: BIG};\n    return 0;", false),
        (
            "let mut m: map<i64, u8> = {};\n    m.insert(1, BIG);\n    return 0;",
            false,
        ),
        ("let s: set<u8> = {BIG};\n    return 0;", false),
        (
            "let mut s: set<u8> = {};\n    s.add(BIG);\n    return 0;",
            false,
        ),
    ]
    .iter()
    .enumerate()
    {
        let main = format!("{decls}fn score() -> i64 {{\n    {body}\n}}\n");
        let stem = format!("const_part_no_fit_{at}");
        assert_eq!(check(&stem, &main, &[]).0, 1, "{main}");
        assert_refused(&stem, &main, &[], &["E2001"]);
        let (ok, log) = eval_passes(&stem, &main, &[], 44);
        let stopped = log.contains("literal") && log.contains("unsupported:");
        assert!(if *tested { ok } else { !ok && stopped }, "{main}:\n{log}");
    }
}

/// `lib_k.LIMIT` is the constant of `lib_k`, whatever an own name `LIMIT` holds.
#[test]
fn a_constant_of_a_written_module_is_judged_by_its_own_value() {
    let seven: &[(&str, &str)] = &[(
        "lib_k",
        "pub const LIMIT: i64 = 7;\npub const E_IO: i64 = -5;\n",
    )];
    let big: &[(&str, &str)] = &[("lib_k", "pub const LIMIT: i64 = 300;\n")];
    let score = |own: &str, body: &str| {
        format!(
            "import lib_k;\n{own}fn low() -> i32 {{ return lib_k.E_IO; }}\n\
             fn score() -> i64 {{\n    {body}\n}}\n"
        )
    };
    let read = "let x: u8 = lib_k.LIMIT;\n    let v: array<u8> = [lib_k.LIMIT];\n    \
                return x as i64 + v[0] as i64 + low() as i64;";
    for (at, own) in ["", "const LIMIT: i64 = 300;\n", "const LIMIT: i64 = 7;\n"]
        .iter()
        .enumerate()
    {
        assert_both(&format!("const_written_{at}"), &score(own, read), seven, 9);
    }
    for (at, own) in ["const LIMIT: i64 = 7;\n", "const LIMIT: i64 = 300;\n"]
        .iter()
        .enumerate()
    {
        for (to, body) in [
            "let x: u8 = lib_k.LIMIT;\n    return x as i64;",
            "let v: array<u8> = [lib_k.LIMIT];\n    return v[0] as i64;",
        ]
        .iter()
        .enumerate()
        {
            let main = format!("import lib_k;\n{own}fn score() -> i64 {{\n    {body}\n}}\n");
            assert_wrong_program(&format!("const_written_no_{at}_{to}"), &main, big, "E2001");
        }
    }
}

#[test]
fn max_beside_an_own_max() {
    let main = r#"import lib_m;
fn max(a: i64, b: i64) -> i64 { if a > b { return a; } return b; }
fn score() -> i64 { return lib_m.M + max(1, 2); }"#;
    let modules = [(
        "lib_m",
        r#"pub const M: i64 = max(3, 4);
"#,
    )];
    assert_build("max_beside_an_own_max", main, &modules, 6);
}

#[test]
fn the_result_of_a_built_in_is_an_i64() {
    let main = r#"import lib_m;
fn min(a: i64, b: i64) -> i64 { return a + b; }
fn score() -> i64 { if lib_m.M + min(0, 0) == 600 { return 1; } return 2; }"#;
    let modules = [(
        "lib_m",
        r#"const U: i64 = 200;
pub const M: i64 = min(3, 4) * U;
"#,
    )];
    assert_build("built_in_beside_a_constant", main, &modules, 1);
}
