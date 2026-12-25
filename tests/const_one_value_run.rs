// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A constant of another module is read with the value and the type that its own module gives
//! it: private constants of other modules, equal constants and names of other modules.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_one_value_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, assert_refused, check};

/// Both engines give `score() == expected`, and `mindc check` passes.
fn right(stem: &str, main: &str, modules: Modules, expected: i64) {
    assert_both(stem, main, modules, expected);
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check\n{log}");
}

/// A private constant of an imported module is no second value of the name, also where its path
/// stands first.
#[test]
fn a_private_constant_of_an_import_gives_no_name() {
    let public = "pub const K: i64 = 5;\n";
    let private = r#"export { fa }
const K: i64 = 1 + 1;
fn fa() -> i64 { return K; }
"#;
    let main = "import mid;\nfn score() -> i64 { return mid.M; }";
    for (stem, shown, hidden) in [
        ("private_constant_second", "aaa", "bbb"),
        ("private_constant_first", "bbb", "aaa"),
    ] {
        let mid = "import aaa;\nimport bbb;\npub const M: i64 = K + 1;\n";
        let modules = [(shown, public), (hidden, private), ("mid", mid)];
        right(stem, main, &modules, 6);
    }
}

/// Two constants that hold one number are one constant, however the number and the type are
/// written.
#[test]
fn a_call_reads_a_constant_of_one_number() {
    let up = "fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }\n";
    let lib = format!("const F: i64 = 3;\n{up}pub const B: i64 = up(10);\n");
    for (stem, own) in [
        ("one_number_written_out", "const F: i64 = 2 + 1;\n"),
        (
            "one_number_behind_an_alias",
            "type Id = i64;\nconst F: Id = 3;\n",
        ),
        ("one_number_of_another_width", "const F: i32 = 3;\n"),
        (
            "one_number_behind_a_name",
            "const G: i64 = 3;\nconst F = G;\n",
        ),
    ] {
        let main =
            format!("import lib_r;\n{own}{up}fn score() -> i64 {{ return lib_r.B + up(0); }}");
        right(stem, &main, &[("lib_r", &lib)], 30);
    }
}

/// Another number is another value.
#[test]
fn a_call_that_reads_another_number_is_refused() {
    let up = "fn up(x: i64) -> i64 { let mut y: i64 = x; y = y * F; return y; }\n";
    let lib = format!("const F: i64 = 2 + 2;\n{up}pub const B: i64 = up(10);\n");
    let main = format!(
        "import lib_r;\nconst F: i64 = 3;\n{up}fn score() -> i64 {{ return lib_r.B + up(0); }}"
    );
    let needles = ["imported_constant_call", "`up`"];
    assert_refused("another_number", &main, &[("lib_r", &lib)], &needles);
}

/// The declared width of a constant is also that of an alias that its module has from another.
#[test]
fn a_constant_of_an_alias_of_a_third_module_keeps_its_width() {
    let types = "pub type Byte = u8;\n";
    let lib = "import types;\npub const A: Byte = 200 + 100;\n";
    let main =
        "import lib_k;\nfn score() -> i64 { if (lib_k.A as i64) != 44 { return 2; } return 1; }";
    right(
        "width_of_a_third_alias",
        main,
        &[("types", types), ("lib_k", lib)],
        1,
    );
}

/// A constant without a written type is an `i64` also behind a `pub import`.
#[test]
fn a_constant_without_a_type_behind_a_pub_import_is_an_i64() {
    let lib = "pub const K = 5;\n";
    let hub = "pub import lib_k;\n";
    let main = r#"import hub;
const V: u8 = 200;
fn h(x: i64) -> i64 { return (K + x) * V; }
fn score() -> i64 { if h(0) != 1000 { return 2; } return 1; }"#;
    let modules = [("lib_k", lib), ("hub", hub)];
    assert_build("untyped_behind_a_hub", main, &modules, 1);
    let (status, log) = check("untyped_behind_a_hub", main, &modules);
    assert_eq!(status, 0, "check\n{log}");
}

/// Only a name that the value binds at its place is not the constant of an import.
#[test]
fn a_bare_import_beside_a_binding_is_that_constant() {
    let inner = "pub const K: i64 = 7;\n";
    let lib = "import lib_a;\npub const A: i64 = match 1 { 1 => K, _ => 0 };\n";
    let main = r#"import lib_b;
const K: i64 = 100;
fn score() -> i64 { if lib_b.A != 7 { return 2; } if K != 100 { return 3; } return 1; }"#;
    let modules = [("lib_a", inner), ("lib_b", lib)];
    right("import_beside_a_match", main, &modules, 1);
}

/// A narrow constant whose number can be worked out shows that number to the checks.
#[test]
fn a_narrow_constant_shows_its_number_to_the_checks() {
    let lib = "pub const N: i32 = 298 + 2;\n";
    let main = r#"import lib_k;
extern "C" { fn take(x: u8); }
fn give() { take(lib_k.N); }
fn score() -> i64 { return 1; }"#;
    let needles = ["cannot hold this value 300"];
    assert_refused(
        "narrow_number_at_a_c_call",
        main,
        &[("lib_k", lib)],
        &needles,
    );
}
