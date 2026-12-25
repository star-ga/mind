// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A cast of an enum value to a number gives the number of its variant, on the compiled build and
//! `mindc test`: `enum E { A = 5, B = 9 }` and `E::B as i64` is 9. It was 1, the place of the
//! variant in the list, without a message.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test enum_numbers_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both_true, assert_build, assert_wrong_program, eval_passes, printed_with,
};

const DECLS: &str = "enum Deny { Bad = 1, Sus = 2, Def = 255 }\n\
    enum Neg { A = -3, B, C = 40, D }\n\
    type Al = Deny;\ntype W = u8;\n\
    struct S { k: i64, d: Deny }\n\
    const K: i64 = Deny::Def as i64;\n\
    const KN: i8 = Deny::Def as i8;\n\
    const KA: [i64; 2] = [Deny::Sus as i64, Deny::Def as i64];\n\
    const KD: Deny = Deny::Def;\n\
    const KU = Deny::Def;\n\
    const KP = (Deny::Def);\n\
    const KF = KC;\n\
    const KC = (KU);\n\
    fn mk(x: i64) -> Deny { if x > 0 { return Deny::Def; } return Deny::Sus; }\n\
    fn num(d: Deny) -> i64 { return d as i64; }\n\
    fn al(d: Al) -> i64 { return d as i64; }\n\
    fn by_ref(d: &Deny) -> i64 { return d as i64; }\n\
    fn id(x: i64) -> i64 { return x; }\n\
    fn elem(a: array<Deny>) -> i64 { return a[1] as i64; }\n\
    fn pair() -> (i64, Deny) { return (1, Deny::Def); }\n\
    fn res(x: i64) -> Result<Deny, i64> { return Ok(mk(x)); }\n";

/// The name, the body and the value of a function.
type Row = (&'static str, &'static str, i64);

/// One function for each row. `score()` is 1 when every row has its value, else 10 and the place
/// of the first wrong row.
fn program(decls: &str, rows: &[Row]) -> String {
    let mut out = decls.to_string();
    let mut calls = String::new();
    for (at, (name, body, value)) in rows.iter().enumerate() {
        out += &format!("fn r_{name}() -> i64 {{ {body} }}\n");
        let wrong = at + 10;
        calls += &format!("if r_{name}() != ({value}) {{ return {wrong}; }}\n");
    }
    out + &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n")
}

/// Every row on both engines, then a control: with another value of the last row both see it.
fn assert_rows(stem: &str, decls: &str, modules: Modules, rows: &[Row]) {
    assert_both_true(stem, &program(decls, rows), modules);
    let mut wrong = rows.to_vec();
    wrong.last_mut().expect("a row").2 += 1;
    let last = i64::try_from(rows.len() + 9).expect("few rows");
    let (stem, wrong) = (format!("{stem}_control"), program(decls, &wrong));
    assert!(!eval_passes(&stem, &wrong, modules, 1).0, "{stem}");
    assert_build(&stem, &wrong, modules, last);
}

#[test]
fn the_number_in_every_form_of_a_value() {
    let rows = [
        ("direct", "return Deny::Def as i64;", 255),
        ("dot", "return Deny.Def as i64;", 255),
        ("paren", "return (Deny::Def) as i64;", 255),
        ("local", "let d = Deny::Def; return d as i64;", 255),
        ("typed", "let d: Deny = Deny::Sus; return d as i64;", 2),
        ("param", "return num(Deny::Def);", 255),
        ("alias", "return al(Deny::Def);", 255),
        ("alias_let", "let d: Al = Deny::Def; return d as i64;", 255),
        ("borrow", "let d = Deny::Def; return by_ref(&d);", 255),
        ("call", "return mk(1) as i64;", 255),
        (
            "field",
            "let s = S { k: 1, d: Deny::Def }; return s.d as i64;",
            255,
        ),
        (
            "element",
            "let a: array<Deny> = [Deny::Sus, Deny::Def]; return a[1] as i64;",
            255,
        ),
        (
            "element_param",
            "let a: array<Deny> = [Deny::Sus, Deny::Def]; return elem(a);",
            255,
        ),
        (
            "for_each",
            "let a: array<Deny> = [Deny::Sus, Deny::Def]; let mut n: i64 = 0; \
             for x in a { n = n + (x as i64); } return n;",
            257,
        ),
        (
            "if_value",
            "let x = id(1); return (if x > 0 { Deny::Def } else { Deny::Bad }) as i64;",
            255,
        ),
        (
            "match_value",
            "let d = match id(1) { 1 => Deny::Def, _ => Deny::Bad, }; return d as i64;",
            255,
        ),
        ("in_match", "return match mk(1) { d => d as i64, };", 255),
        (
            "scrutinee",
            "return match (mk(1) as i64) { 255 => 3, _ => 0, };",
            3,
        ),
        (
            "option",
            "let o = Some(Deny::Def); return match o { Some(d) => d as i64, None => 0, };",
            255,
        ),
        (
            "unwrap",
            "let o: Option<Deny> = Some(Deny::Def); return o.unwrap() as i64;",
            255,
        ),
        (
            "result",
            "return match res(1) { Ok(d) => d as i64, Err(e) => e, };",
            255,
        ),
        ("tuple", "let t = (1, Deny::Def); return t.1 as i64;", 255),
        ("tuple_call", "return pair().1 as i64;", 255),
        ("tuple_let", "let (a, d) = pair(); return d as i64;", 255),
        (
            "assigned",
            "let mut d = Deny::Bad; let mut i: i64 = 0; \
             while i < 2 { d = Deny::Def; i = i + (d as i64); } return i;",
            255,
        ),
        (
            "shadowed",
            "let d = Deny::Def; let d: i64 = 7; return d as i64;",
            7,
        ),
        (
            "index",
            "let a: [i64; 3] = [5, 6, 7]; return a[Deny::Sus as i64];",
            7,
        ),
        (
            "condition",
            "if Deny::Def as i64 > 200 { return 4; } return 0;",
            4,
        ),
        (
            "operator",
            "return (mk(1) as i64) * 2 + (Deny::Sus as i64);",
            512,
        ),
    ];
    assert_rows("values", DECLS, &[], &rows);
}

#[test]
fn the_number_in_a_constant() {
    let rows = [
        ("value", "return K;", 255),
        ("narrow", "return KN as i64;", -1),
        ("array", "return KA[1];", 255),
        ("of_the_enum", "return KD as i64;", 255),
        ("without_a_type", "return KU as i64;", 255),
        ("in_parentheses", "return KP as i64;", 255),
    ];
    assert_rows("constants", DECLS, &[], &rows);
}

/// The type of the number is `i64`, and the cast table gives the value for each target.
#[test]
fn the_number_in_every_target_type() {
    let rows = [
        ("negative", "return Neg::A as i64;", -3),
        ("next", "return Neg::B as i64;", -2),
        ("gap", "let d = Neg::D; return d as i64;", 41),
        ("i8", "return Neg::A as i8 as i64;", -3),
        ("u8", "return Deny::Def as u8 as i64;", 255),
        ("i16", "return Deny::Def as i16 as i64;", 255),
        ("u16", "return Deny::Def as u16 as i64;", 255),
        ("i32", "return Deny::Def as i32 as i64;", 255),
        ("u32", "return Deny::Def as u32 as i64;", 255),
        ("u64", "return Deny::Def as u64 as i64;", 255),
        ("alias", "return Deny::Def as W as i64;", 255),
        // 255 is outside `i8`, and -3 is outside the unsigned types.
        ("i8_wraps", "return mk(1) as i8 as i64;", -1),
        ("u8_wraps", "let d = Neg::A; return d as u8 as i64;", 253),
        (
            "u32_wraps",
            "let d = Neg::A; return d as u32 as i64;",
            4_294_967_293,
        ),
        (
            "u64_wraps",
            "return (Neg::A as u64 / 2) as i64;",
            i64::MAX - 1,
        ),
        (
            "narrow_sum",
            "let a = Deny::Def as u8; return (a + 11) as i64;",
            10,
        ),
    ];
    assert_rows("targets", DECLS, &[], &rows);
}

/// The place in the list is what `match` and `==` read, and what a cast of an enum without
/// written numbers gives.
#[test]
fn the_tag_stays_the_place_in_the_list() {
    let rows = [
        (
            "arms",
            "return match mk(1) { Deny::Bad => 10, Deny::Sus => 20, Deny::Def => 30, };",
            30,
        ),
        (
            "equal",
            "if mk(1) == Deny::Def && mk(0) != Deny::Def { return 5; } return 0;",
            5,
        ),
    ];
    assert_rows("tags", DECLS, &[], &rows);
    let plain = "enum P { A, B, C }\nenum Z { A = 0, B = 1 }\n\
        fn score() -> i64 { return (P::C as i64) * 10 + (Z::B as i64); }";
    assert_build("places", plain, &[], 21);
}

/// An enum value that a closure keeps is an `i64` in the build. `mindc test` runs no closure.
#[test]
fn the_number_in_a_closure() {
    let rows = [
        (
            "captured",
            "let d = Deny::Def; let g = |d; x: i64| -> i64 { x + (d as i64) }; return g(1);",
            256,
        ),
        ("bare", "let d = Def; return d as i64;", 255),
        ("of_a_constant", "return KC as i64;", 255),
        (
            "popped",
            "let mut a: array<Deny> = [Deny::Sus, Deny::Def]; return a.pop() as i64;",
            255,
        ),
        ("of_a_constant_below", "return KF as i64;", 255),
    ];
    assert_build("records", &program(DECLS, &rows), &[], 1);
}

const LIB: &str = "pub enum Deny { Bad = 1, Sus = 2, Def = 255 }\n\
    pub enum Pay { Bad(i64), Oth }\n\
    pub struct Bx { d: Deny }\npub type Lal = Deny;\n\
    pub const LK: i64 = Deny::Def as i64;\npub const LD = Deny::Def;\n\
    pub fn mk() -> Deny { return Deny::Def; }\n\
    pub fn num(d: Deny) -> i64 { return d as i64; }\n\
    pub fn pay() -> Pay { return Pay::Bad(4); }\n\
    pub fn bx() -> Bx { return Bx { d: Deny::Def }; }\n";

#[test]
fn the_number_of_an_imported_enum() {
    let decls = "use lib_a;\nfn f(d: lib_a.Deny) -> i64 { return d as i64; }\n\
        fn g(d: Lal) -> i64 { return d as i64; }\n";
    let rows = [
        ("inside", "return lib_a.num(lib_a.mk());", 255),
        ("result", "return lib_a.mk() as i64;", 255),
        ("let_result", "let d = lib_a.mk(); return d as i64;", 255),
        ("param", "return f(lib_a.mk());", 255),
        ("alias", "return g(lib_a.mk());", 255),
        ("dot", "return lib_a.Deny.Def as i64;", 255),
        ("path", "return lib_a.Deny::Def as i64;", 255),
        ("bare_enum", "let d = Deny::Sus; return d as i64;", 2),
        ("field", "return lib_a.bx().d as i64;", 255),
        ("constant", "return lib_a.LK;", 255),
        ("constant_of_it", "return lib_a.LD as i64;", 255),
    ];
    assert_rows("imported", decls, &[("lib_a", LIB)], &rows);
    // A type of a module that this one does not import.
    let through = "use lib_c;\npub fn give() -> lib_c.Tr { return lib_c.tr(); }\n";
    let far = "pub enum Tr { X = 60, Y }\npub fn tr() -> Tr { return Tr::Y; }\n";
    let rows = [("far", "return lib_a.give() as i64;", 61)];
    let modules = [("lib_a", through), ("lib_c", far)];
    assert_rows("through", "use lib_a;\n", &modules, &rows);
}

/// Two modules declare an enum of one name: only the tag tells the two apart, and a cast gave
/// that tag also for an enum without written numbers (`4294967297` for the second variant).
#[test]
fn two_enums_of_one_name_keep_their_numbers_in_the_build() {
    let other = "pub enum Deny { X, Def = 31 }\npub fn mkb() -> Deny { return Deny::Def; }\n\
        pub enum Pc { A, B, C }\npub fn pc() -> Pc { return Pc::C; }\n";
    let decls = "use lib_a;\nuse lib_b;\nenum Deny { Def = 8, Oth }\nenum Pc { A, B }\nenum Pay { Bad = 3, Oth = 11 }\n";
    let rows = [
        ("own", "return Deny::Oth as i64;", 9),
        ("first", "return lib_a.mk() as i64;", 255),
        ("second", "return lib_b.mkb() as i64;", 31),
        ("inside", "return lib_a.num(lib_a.mk());", 255),
        (
            "plain",
            "return (lib_b.pc() as i64) * 10 + (Pc::B as i64);",
            21,
        ),
        ("beside_a_record", "return Pay::Oth as i64;", 11),
    ];
    let main = program(decls, &rows);
    let modules = [("lib_a", LIB), ("lib_b", other)];
    assert_build("one_name", &main, &modules, 1);
    // `mindc test` stops at a variant with two numbers where the cast stands in a `let` or in a
    // `return`; a variant with a number of its own is right.
    for row in &rows[..4] {
        let main = program(decls, &[*row]);
        let (ok, log) = eval_passes(&format!("eval_{}", row.0), &main, &modules, 1);
        assert_eq!(ok, row.0 == "own", "{}:\n{log}", row.0);
        assert_eq!(!ok, log.contains("unsupported operation"), "{log}");
    }
    // Known limit: a cast that a `match` takes does not stop. The build gives 1, which is right,
    // and `mindc test` takes the other arm and gives 2.
    let taken = "let d = lib_a.mk(); return match d as i64 { 255 => 1, _ => 2 };";
    for (name, decls) in [("arm", decls), ("arm_far", "use lib_a;\nuse lib_b;\n")] {
        let main = program(decls, &[(name, taken, 1)]);
        assert_build(&format!("built_{name}"), &main, &modules, 1);
        let main = program(decls, &[(name, taken, 2)]);
        let (ok, log) = eval_passes(&format!("eval_{name}"), &main, &modules, 1);
        assert!(ok, "{name}:\n{log}");
    }
    // An enum of the file with the name counts for no value of the other one, in a condition too.
    let main = "use lib_a;\nenum Deny { Def, Oth }\n\
        fn score() -> i64 { if lib_a.mk() { return 1; } return 0; }\n";
    let (ok, log) = eval_passes("one_name_truth", main, &modules, 0);
    assert!(!ok, "255 is true:\n{log}");
}

/// `print` writes the number as a cast gives it: it wrote the tag, 4294967297 for `E::Q` here.
#[test]
fn a_print_writes_the_number() {
    let lib = "pub enum E { Q, P, Z }\npub fn last() -> i64 { print(E::Z); return 0; }\n";
    let main = "use lib_a;\nenum E { P, Q }\nenum N { A = 5, B }\nfn by(e: E) { print(e); }\n\
        fn score() -> i64 { print(E::Q); by(E::P); lib_a.last(); print(N::B); return 1; }\n";
    if let Some(text) = printed_with("print_number", main, &[("lib_a", lib)]) {
        assert_eq!(text, "1\n0\n2\n6\n");
    }
}

/// A cast stands between an enum without values and an integer type. The address of a record has one
/// too, to an integer that holds it (`plain_enum_run`).
#[test]
fn every_other_cast_is_refused_by_every_command() {
    let decls = "enum E { A = 5, B }\nenum F { X, Y }\nenum W { V(i64) = 4, U = 9 }\n\
        struct P { k: i64 }\nfn id(x: i64) -> i64 { return x; }\n";
    for (stem, body) in [
        ("to_the_enum", "let e = id(1) as E; return 1;"),
        ("to_another_enum", "let e = E::B as F; return 1;"),
        ("to_a_float", "let e = E::B as f64; return 1;"),
        ("of_a_value", "return W::V(4) as i64;"),
        ("of_a_unit_variant", "return W::U as i64;"),
        ("of_a_narrow", "return (W::U as u8) as i64;"),
        (
            "of_a_struct",
            "let p = P { k: 1 }; return (p as i32) as i64;",
        ),
        ("of_a_tuple", "let t = (1, 2); return (t as i32) as i64;"),
        ("of_an_option", "return (Some(4) as u8) as i64;"),
        ("of_an_import", "return lib_a.pay() as i64;"),
    ] {
        let main = format!("use lib_a;\n{decls}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[("lib_a", LIB)], "E2016");
    }
}
