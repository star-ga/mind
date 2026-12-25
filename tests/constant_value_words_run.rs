// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a constant is read with the names of its own module, not with those of the reader.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        constant_value_words_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, check};

/// Check, test and build of one program, with the two import lines `first` of the module
/// `module` in both orders. `rest` is that module after the lines.
fn in_both_orders(
    stem: &str,
    main: &str,
    others: Modules,
    module: (&str, [&str; 2], &str),
    expected: i64,
) {
    let (name, [first, second], rest) = module;
    for (turn, lines) in [[first, second], [second, first]].iter().enumerate() {
        let stem = format!("{stem}_{turn}");
        let source = format!("{}\n{}\n{rest}", lines[0], lines[1]);
        let mut modules = others.to_vec();
        modules.push((name, &source));
        let (status, log) = check(&stem, main, &modules);
        assert_eq!(status, 0, "{stem}: check\n{log}");
        assert_both(&stem, main, &modules, expected);
    }
}

const READER: &str = "import rates;\nfn score() -> i64 { return rates.X; }";

/// Mutant: with a word list of its own the value takes the last part of a renamed import and
/// gives 12, where the same text in a function body gives 21.
#[test]
fn a_word_in_a_constant_means_what_it_means_in_a_function_body() {
    let others = [
        ("a", "pub const K: i64 = 1;\n"),
        ("b", "pub const K: i64 = 2;\n"),
    ];
    let lines = ["import a as b;", "import b as a;"];
    let value = "pub const X: i64 = a.K * 10 + b.K;\n";
    in_both_orders("swapped", READER, &others, ("rates", lines, value), 21);
    let body = "pub fn x() -> i64 { return a.K * 10 + b.K; }\n";
    let main = "import rates;\nfn score() -> i64 { return rates.x(); }";
    in_both_orders("swapped_body", main, &others, ("rates", lines, body), 21);
}

/// `codec` is the new name of `left`; the module `codec` has another name in this file.
#[test]
fn a_word_that_as_gave_is_not_the_module_of_that_name() {
    let others = [
        ("left", "pub const K: i64 = 7;\n"),
        ("codec", "pub const K: i64 = 9;\n"),
    ];
    let lines = ["import left as codec;", "import codec as other;"];
    let value = "pub const X: i64 = codec.K * 10 + other.K;\n";
    in_both_orders("new_name", READER, &others, ("rates", lines, value), 79);
}

/// The whole path, written from the root, is the word of its import in a value too.
#[test]
fn a_path_from_the_root_in_a_constant_names_its_module() {
    let others = [
        ("leaf", "pub const K: i64 = 7;\n"),
        ("other", "pub const Z: i64 = 1;\n"),
    ];
    let lines = ["import crate.leaf;", "import other;"];
    let value = "const K: i64 = 3;\npub const X: i64 = crate.leaf.K * 10 + K;\n";
    in_both_orders("from_root", READER, &others, ("rates", lines, value), 73);
}

const GEO: (&str, &str) = (
    "geo",
    "pub struct Pt { x: i64, y: i64 }\npub fn xof(p: Pt) -> i64 { return p.x; }\n",
);
const FACE: (&str, &str) = ("face", "pub import geo;\n");
const OTHER: (&str, &str) = ("other", "pub const Z: i64 = 1;\n");
const ORIGIN: &str = "pub const ORIGIN: Pt = Pt { x: 5, y: 9 };\n";

/// Mutant: with `own_layouts` for the structs that the module declares alone, the literal takes
/// the layout of the reader and `xof` gives 9.
#[test]
fn a_literal_in_a_constant_has_the_layout_that_its_module_imports() {
    let main = "import geo;\nimport mid;\nstruct Pt { y: i64, x: i64 }\n\
                fn score() -> i64 { let p = mid.ORIGIN\n return geo.xof(p); }";
    let cases = [
        ("layout_import", "import geo;"),
        ("layout_item", "use geo.Pt;"),
        ("layout_passed_on", "import face;"),
    ];
    for (stem, line) in cases {
        let others = [GEO, FACE, OTHER];
        let lines = [line, "import other;"];
        in_both_orders(stem, main, &others, ("mid", lines, ORIGIN), 5);
    }
}
