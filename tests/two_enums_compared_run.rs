// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `a == b` on the values of two enums compares their numbers and gets the warning `value_change`.
//! Another file of the project that declares both enums too, imported or not, changes nothing. One
//! that declares only one of them moves the numbers of that one: the comparison stays refused.
//!
//! Mutant: only an enum that runs from 0 counts by its number.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test two_enums_compared_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused, check};

const NEAR: (&str, &str) = ("near", "pub enum E { A, B }\npub enum F { X, Y }\n");
/// The other file of the project, where it declares none of the two enums or both.
const NONE_OR_BOTH: [(&str, Option<&str>); 5] = [
    ("no_other", None),
    ("another", Some("pub enum G { A, B }\n")),
    ("both", Some("pub enum E { A, B }\npub enum F { X, Y }\n")),
    ("turned", Some("pub enum E { B, A }\npub enum F { Y, X }\n")),
    ("without_pub", Some("enum E { A, B }\nenum F { X, Y }\n")),
];

/// `score` has the bit of each pair for which `symbol` holds, by locals and by parameters.
fn program(imports: &str, symbol: &str) -> String {
    let pairs = [("A", "X", 1), ("B", "Y", 2), ("A", "Y", 4), ("B", "X", 8)];
    let lines: String = pairs
        .iter()
        .map(|(a, b, bit)| {
            format!(
                "    {{ let a = near.E.{a}; let b = near.F.{b}; if a {symbol} b {{ s += {bit}; }} }}\n    \
                 s += of(near.E.{a}, near.F.{b}) * {bit} * 16;\n"
            )
        })
        .collect();
    format!(
        "{imports}fn of(a: near.E, b: near.F) -> i64 {{ if a {symbol} b {{ return 1; }} return 0; }}\n\
         fn score() -> i64 {{\n    let mut s = 0;\n{lines}    return s;\n}}\n"
    )
}

fn project(other: Option<&'static str>) -> Vec<(&'static str, &'static str)> {
    let other = other.map(|text| ("aa", text));
    [Some(NEAR), other].into_iter().flatten().collect()
}

#[test]
fn a_file_that_declares_both_enums_takes_no_comparison_away() {
    for (symbol, bits) in [("==", 3), ("!=", 12)] {
        for (name, other) in NONE_OR_BOTH {
            for imports in ["import near;\n", "import aa;\nimport near;\n"] {
                if other.is_none() && imports.contains("aa") {
                    continue;
                }
                let stem = format!("two_enums_{name}_{bits}_{}", imports.len());
                let (main, files) = (program(imports, symbol), project(other));
                let (code, log) = check(&stem, &main, &files);
                assert_eq!(code, 0, "{stem}: check\n{log}");
                assert!(log.contains("value_change"), "{stem}: the warning\n{log}");
                assert_build(&stem, &main, &files, bits * 17);
            }
        }
    }
}

/// The twin: the numbers of one enum begin elsewhere, so `==` would not compare the places.
#[test]
fn a_file_that_declares_one_of_the_two_enums_keeps_the_refusal() {
    for (name, other) in [
        ("one_e", "pub enum E { A, B }\n"),
        ("one_f", "pub enum F { X, Y }\n"),
    ] {
        let main = program("import near;\n", "==");
        let files = project(Some(other));
        assert_refused(&format!("two_enums_{name}"), &main, &files, &["E2004"]);
    }
}
