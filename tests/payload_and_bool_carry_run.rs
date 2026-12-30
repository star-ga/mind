// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a build reads out of a variant and what a loop carries: a payload type that an imported
//! module names by an alias, a literal that such a payload cannot hold, and a `bool` that a loop
//! takes from one round to the next.
//!
//! An alias of an imported module was read with the names of the module that matched, so an
//! unsigned payload divided signed; a literal too wide for a payload was cut; a comparison
//! assigned to a carried `bool` stopped the back end.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test payload_and_bool_carry_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;
use common::project_parity::{Modules, assert_both};

/// `score()` gives `want` on both engines.
fn gives(stem: &str, decls: &str, body: &str, want: i64) {
    let program = format!("{decls}fn score() -> i64 {{\n{body}\n}}\n");
    assert_both(stem, &program, &[], want);
}

/// Mutant: the loop passes the `i1` of the comparison on an edge that declares an `i64`.
#[test]
fn a_loop_carries_a_bool_that_a_comparison_gave() {
    gives(
        "carry_bool",
        "",
        "let mut go: bool = true\n let mut i: i64 = 0\n while go { i = i + 1\n go = i < 3 }\n return i",
        3,
    );
    gives(
        "carry_cast",
        "",
        "let mut go: i64 = 1\n let mut i: i64 = 0\n while go == 1 { i = i + 1\n go = (i < 3) as i64 }\n return i",
        3,
    );
    gives(
        "carry_break",
        "",
        "let mut b: bool = false\n let mut i: i64 = 0\n while i < 9 { i = i + 1\n b = i > 2\n if b { break } }\n if b { return i }\n return 0",
        3,
    );
}

/// The enum, its alias and a value of it in a module that reads them with another `H`.
const LIB: &str = "pub type H = u64\npub type N = u8\npub enum W { In(H), No }\n\
                   pub enum V { In(N), No }\npub fn mk() -> W { return W::In(9223372036854788153) }\n\
                   pub fn small() -> V { return V::In(200) }\n";

/// Mutant: `Decls::payload` of the integer pass reads the alias with the names of the module
/// that matches, so the division is signed.
#[test]
fn an_alias_of_an_imported_payload_is_read_in_its_module() {
    let modules: Modules = &[("lib_a", LIB)];
    let third = "return match lib_a.mk() { lib_a.W::In(x) => (x / 3) % 100, _ => 0 }";
    for (stem, decls) in [
        ("payload_alias", "type H = i64\n"),
        ("payload_alias_own", ""),
    ] {
        let main = format!("import lib_a\n{decls}fn score() -> i64 {{\n {third} \n}}\n");
        assert_both(stem, &main, modules, 17);
    }
    let wraps = "import lib_a\ntype N = i64\nfn score() -> i64 {\n \
                 return match lib_a.small() { lib_a.V::In(x) => (x + 100) as i64, _ => 0 }\n}\n";
    assert_both("payload_alias_narrow", wraps, modules, 44);
}

/// A payload is cut to its width and read with the sign of its type, as each other place.
#[test]
fn a_literal_over_the_width_of_a_payload_is_cut() {
    gives(
        "payload_literals",
        "type H = u8\nenum W { In(H), No }\nenum S { In(i8), No }\n\
         fn w(v: W) -> i64 { return match v { W::In(x) => x as i64, _ => 0 } }\n\
         fn s(v: S) -> i64 { return match v { S::In(x) => x as i64, _ => 0 } }\n",
        "let a = if w(W::In(300)) == 44 { 1 } else { 0 }\n \
         let b = if w(W::In(-1)) == 255 { 2 } else { 0 }\n \
         let c = if w(W::In(-129)) == 127 { 4 } else { 0 }\n \
         let d = if s(S::In(200)) == -56 { 8 } else { 0 }\n \
         let e = if s(S::In(-128)) == -128 { 16 } else { 0 }\n \
         let f = if w(W::In(255)) == 255 { 32 } else { 0 }\n return a + b + c + d + e + f",
        63,
    );
    let modules: Modules = &[("lib_a", LIB)];
    let far = "import lib_a\ntype N = i64\nfn score() -> i64 {\n \
               return match lib_a.V::In(300) { lib_a.V::In(x) => x as i64, _ => 0 }\n}\n";
    assert_both("payload_literal_imported", far, modules, 44);
}

/// A payload has the width and the sign of its type, as each other place.
#[test]
fn a_payload_has_the_width_and_the_sign_of_its_type() {
    gives(
        "payload_literals_with_casts",
        "type H = u8\nenum W { In(H), No }\nenum S { In(i8), No }\n\
         fn w(v: W) -> i64 { return match v { W::In(x) => x as i64, _ => 0 } }\n\
         fn s(v: S) -> i64 { return match v { S::In(x) => x as i64, _ => 0 } }\n",
        "let a = if w(W::In(300 as u8)) == 44 { 1 } else { 0 }\n \
         let b = if w(W::In(-1 as u8)) == 255 { 2 } else { 0 }\n \
         let c = if w(W::In(-129 as u8)) == 127 { 4 } else { 0 }\n \
         let d = if s(S::In(200 as i8)) == -56 { 8 } else { 0 }\n \
         let e = if s(S::In(-128)) == -128 { 16 } else { 0 }\n \
         let f = if w(W::In(255)) == 255 { 32 } else { 0 }\n return a + b + c + d + e + f",
        63,
    );
    let modules: Modules = &[("lib_a", LIB)];
    let far = "import lib_a\ntype N = i64\nfn score() -> i64 {\n \
               return match lib_a.V::In(300 as u8) { lib_a.V::In(x) => x as i64, _ => 0 }\n}\n";
    assert_both("payload_literal_imported_with_a_cast", far, modules, 44);
}

/// Mutant: `narrow_payload` is not asked, and 300 is stored as 44 without a word.
#[test]
fn a_literal_above_a_payload_is_a_warning() {
    for (name, call, warns) in [
        ("payload_above", "W::In(300)", true),
        ("payload_signed", "S::In(200)", true),
        ("payload_most", "W::In(255)", false),
        ("payload_negative", "W::In(-1)", false),
        ("payload_cast", "W::In(300 as u8)", false),
        ("payload_bits", "W::In(0x12C)", false),
    ] {
        let source = format!(
            "type H = u8\nenum W {{ In(H), No }}\nenum S {{ In(i8), No }}\n\
             fn main() -> i64 {{\n let v = {call}\n return 0;\n}}\n"
        );
        let (rc, out) = legs::check("payload_literal", name, &source);
        assert_eq!(rc, 0, "{name}: {out}");
        assert_eq!(out.contains("above the largest"), warns, "{name}: {out}");
        // Release 0.11 refuses a number below zero and too many bits too.
        let fits = matches!(name, "payload_most" | "payload_cast");
        assert_eq!(out.contains("release 0.11 refuses it"), !fits, "{out}");
    }
}

/// A literal over the width of a part of a variant is cut, named or in parentheses, in the build
/// and in `mindc test`, and `mindc check` warns at it.
#[test]
fn a_literal_over_a_part_of_a_variant_is_cut_and_warned() {
    for (at, (decls, make, arm)) in [
        (
            "enum E { F { x: u8 }, G }",
            "E::F { x: 300 }",
            "E::F { x } => { return x as i64; }",
        ),
        (
            "enum E { F { x: i8 }, G }",
            "E::F { x: 200 }",
            "E::F { x } => { return x as i64 + 100; }",
        ),
        (
            "enum E { F { x: u8, y: i8 }, G }",
            "E::F { y: 200, x: 300 }",
            "E::F { x, y } => { return x as i64 + y as i64 + 56; }",
        ),
        (
            "enum E { F(u8, i8), G }",
            "E::F(300, 200)",
            "E::F(x, y) => { return x as i64 + y as i64 + 56; }",
        ),
    ]
    .iter()
    .enumerate()
    {
        let program = format!(
            "{decls}\nfn score() -> i64 {{\n    let e = {make}\n    \
             match e {{\n        {arm},\n        E::G => {{ return 0; }},\n    }}\n    return 9;\n}}\n"
        );
        assert_both(&format!("variant_part_over_{at}"), &program, &[], 44);
        let cast = program
            .replace("300", "300 as u8")
            .replace("200", "200 as i8");
        assert_both(&format!("variant_part_{at}"), &cast, &[], 44);
        let (rc, out) = legs::check(
            "payload_and_bool_carry_run",
            &format!("part_{at}"),
            &program,
        );
        assert!(rc == 0 && out.contains("above the largest"), "{rc} {out}");
    }
}
