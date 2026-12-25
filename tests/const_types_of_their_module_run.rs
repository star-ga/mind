// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A constant of another module has the value and the type that its own module gives it. Each
//! reader stands beside the same text written in its own file.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_types_of_their_module_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, check};

/// A constant without a written type is an `i64`, also for a reader.
#[test]
fn an_integer_constant_without_a_type_is_an_i64_for_its_readers() {
    let lib = r#"const K = 5;
const U: u8 = 200;
fn f(x: i64) -> i64 { let y = K + x; return y * U; }
fn h(x: i64) -> i64 { return (K + x) * U; }
pub const BIG: i64 = f(0);
pub const SUM: i64 = h(0);
"#;
    let main = r#"import lib_k;
const J = 5;
const V: u8 = 200;
fn g(x: i64) -> i64 { let y = J + x; return y * V; }
fn score() -> i64 {
    if g(0) != 1000 { return 2; }
    if lib_k.BIG != g(0) { return 3; }
    if lib_k.SUM != 1000 { return 4; }
    if lib_k.K * V != 1000 { return 5; }
    return 1;
}"#;
    assert_both("untyped_integer_constant", main, &[("lib_k", lib)], 1);
}

/// The same in the value of a constant that has no call.
#[test]
fn an_integer_constant_without_a_type_is_an_i64_in_a_constant() {
    let lib = r#"pub const K = 5;
const U: u8 = 200;
pub const M: i64 = (K + 1) * U;
"#;
    let main = r#"import lib_k;
const J = 5;
const V: u8 = 200;
fn n() -> i64 { return (J + 1) * V; }
fn score() -> i64 {
    if n() != 1200 { return 2; }
    if lib_k.M != n() { return 3; }
    return 1;
}"#;
    assert_build("untyped_constant_in_a_constant", main, &[("lib_k", lib)], 1);
}

/// A new name of a constant has its type: `u8` arithmetic wraps for each reader.
#[test]
fn a_new_name_of_a_constant_has_its_type_for_its_readers() {
    let lib = r#"pub const U: u8 = 200;
pub const K2 = U;
"#;
    let main = r#"import lib_k;
const V: u8 = 200;
const J2 = V;
fn n() -> i64 { let w: i64 = J2 * 2; return w; }
fn score() -> i64 {
    if n() != 144 { return 2; }
    let w: i64 = lib_k.K2 * 2;
    if w != n() { return 3; }
    return 1;
}"#;
    assert_both("renamed_narrow_constant", main, &[("lib_k", lib)], 1);
}

/// The value of a constant of a narrow type is the one that its width holds.
#[test]
fn a_narrow_constant_keeps_its_width_for_its_readers() {
    let lib = r#"type Byte = u8;
fn id(x: i64) -> i64 { return x; }
pub const SUM_U8: u8 = 200 + 100;
pub const CUT_U8: u8 = id(300) as u8;
pub const BYTE_U8: Byte = 200 + 100;
pub const NEG_I32: i32 = -5;
pub const FOUR_U32: u32 = 2 + 2;
"#;
    let main = r#"import lib_k;
const W: u8 = 200 + 100;
fn score() -> i64 {
    if (W as i64) != 44 { return 2; }
    if (lib_k.SUM_U8 as i64) != (W as i64) { return 3; }
    if (lib_k.CUT_U8 as i64) != 44 { return 4; }
    if (lib_k.BYTE_U8 as i64) != 44 { return 5; }
    if (lib_k.NEG_I32 as i64) != -5 { return 6; }
    if (lib_k.FOUR_U32 as i64) != 4 { return 7; }
    return 1;
}"#;
    assert_both("imported_narrow_constant", main, &[("lib_k", lib)], 1);
}

/// A result of 64 bits does not go into a narrow constant without the cast.
#[test]
fn a_narrow_constant_of_a_call_result_needs_the_cast() {
    let lib = "fn id(x: i64) -> i64 { return x; }\npub const CUT_U8: u8 = id(300);\n";
    let main = "import lib_k;\nfn score() -> i64 { return lib_k.CUT_U8 as i64; }";
    let modules = [("lib_k", lib)];
    let message = "a constant of type `u8` cannot hold this value of type `i64`";
    let (status, log) = check("cut_without_cast_check", main, &modules);
    assert_eq!(status, 1, "{log}");
    let named = log.contains("[type_check::E2001]");
    assert!(named && log.contains(message), "{log}");
    assert_refused("cut_without_cast", main, &modules, &["[E2001]", message]);
}

/// A bare name in a constant's value that its module has from an import is that constant, not
/// one of the reader.
#[test]
fn a_bare_name_of_an_import_is_the_constant_of_that_module() {
    let lib = "pub const K: i64 = 7;\n";
    let mid = "import lib_a;\npub const M: i64 = K + 1;\n";
    let main = r#"import mid;
const K: i64 = 100;
const J: i64 = 7;
const W: i64 = J + 1;
fn score() -> i64 {
    if W != 8 { return 2; }
    if mid.M != W { return 3; }
    if K != 100 { return 4; }
    return 1;
}"#;
    assert_both(
        "bare_name_of_an_import",
        main,
        &[("lib_a", lib), ("mid", mid)],
        1,
    );
}

/// Where several imports give the name, with several values, the constant has no value.
#[test]
fn a_bare_name_that_several_imports_give_is_refused() {
    let lib = "pub const K: i64 = 7;\n";
    let other = "pub const K: i64 = 9;\n";
    let mid = "import lib_a;\nimport lib_b;\npub const M: i64 = K + 1;\n";
    let main = "import mid;\nfn score() -> i64 { return mid.M; }";
    let modules = [("lib_a", lib), ("lib_b", other), ("mid", mid)];
    let needles = ["imported_constant_call", "several imports"];
    assert_refused("bare_name_of_two_imports", main, &modules, &needles);
}

/// Two functions of one text are not one function where a constant that they read, or one that it
/// reads, has another value or type, or is a constant for one of them only.
#[test]
fn a_call_whose_constants_differ_further_down_is_refused() {
    let lib = r#"const G: i64 = 1;
const F: i64 = G + 1;
fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }
pub const B: i64 = up(10);
"#;
    let main = r#"import lib_r;
const G: i64 = 5;
const F: i64 = G + 1;
fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }
fn score() -> i64 { return lib_r.B + up(0); }"#;
    let needles = ["imported_constant_call", "`up`"];
    assert_refused(
        "constant_of_a_constant_differs",
        main,
        &[("lib_r", lib)],
        &needles,
    );
}

/// Where they are equal all the way down, the call stays and has its value.
#[test]
fn a_call_whose_constants_are_equal_has_its_value() {
    let lib = r#"const G: i64 = 1;
const F: i64 = G + 1;
fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }
pub const B: i64 = up(10);
"#;
    let main = r#"import lib_r;
const G: i64 = 1;
const F: i64 = G + 1;
fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }
fn score() -> i64 { if lib_r.B + up(1) == 22 { return 1; } return 2; }"#;
    assert_both("constant_of_a_constant_equal", main, &[("lib_r", lib)], 1);
}

/// A name of a pattern that an imported constant without a type has too stays a binding of the
/// matched value, with the type of that value.
#[test]
fn a_binding_with_the_name_of_an_imported_constant_keeps_its_type() {
    let lib = "pub const step = 5;\n";
    let main = r#"import lib_k;
fn pick(o: u8) -> i64 { let r: i64 = match o { 0 => 1, step => (step + step) as i64 }; return r; }
fn twin(o: u8) -> i64 { let r: i64 = match o { 0 => 1, other => (other + other) as i64 }; return r; }
fn score() -> i64 { if pick(200) != twin(200) { return 2; } return 1; }"#;
    assert_build(
        "binding_beside_an_imported_constant",
        main,
        &[("lib_k", lib)],
        1,
    );
}

/// Known limit: a constant named `T` of an import is refused by name, where its value 3 would be
/// right. It is why the constants of the tests above have names of more than one letter where a
/// `T` would have stood.
#[test]
fn an_imported_constant_named_t_is_refused() {
    let lib = [("lib_k", "pub const T: i64 = 3;\n")];
    let main = "import lib_k;\nfn score() -> i64 { return lib_k.T; }";
    let message = "unknown identifier `lib_k`";
    let (status, log) = check("constant_named_t_check", main, &lib);
    assert!(status == 1 && log.contains(message), "{log}");
    assert_refused("constant_named_t", main, &lib, &["[E2002]", message]);
}
