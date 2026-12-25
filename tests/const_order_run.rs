// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The order of constants is free: a constant may read one that stands below it.
//!
//! Every right value is worked out from the source. A constant that is defined through itself has
//! no value: each constant of the cycle is named with its line.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_order_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    Outcome, assert_both, assert_both_true, assert_build, build_outcome, can_build, eval_passes,
};

#[test]
fn a_constant_reads_one_that_stands_below_it() {
    for ty in ["i8", "i16", "i32", "i64", "u8", "u64"] {
        let main = format!(
            "const A: {ty} = B + B;\nconst C: {ty} = K + 1;\nconst B: {ty} = K;\nconst K: {ty} = 7;\n\
             fn score() -> i64 {{\n    if (A as i64) != 14 {{ return 2; }}\n    \
             if (C as i64) != 8 {{ return 3; }}\n    return 1;\n}}\n"
        );
        assert_both_true(&format!("const_below_{ty}"), &main, &[]);
    }
    let steps = "const A: i64 = 1 + B;\nconst B: i64 = C * 2;\nconst C: i64 = D - 3;\n\
        const G: f64 = H + 1.5;\nconst H: f64 = 2.5;\nconst D: i64 = 10;\n\
        const T: bool = A > 14;\nconst L: [i64; 2] = [A + 1, 2 + D];\n";
    let main = format!(
        "{steps}fn score() -> i64 {{\n    if A != 15 {{ return 2; }}\n    if G != 4.0 {{ return 3; }}\n    \
         if !T {{ return 4; }}\n    if L[0] != 16 {{ return 5; }}\n    if L[1] != 12 {{ return 6; }}\n    \
         return 1;\n}}\n"
    );
    assert_both("const_below_steps", &main, &[], 1);
}

#[test]
fn an_imported_constant_reads_one_that_stands_below_it() {
    let lib: &[(&str, &str)] = &[(
        "limits",
        "pub const N: i64 = M + M;\npub const M: i64 = 6;\n",
    )];
    // `limits.N` is no constant of this module: `N` is not defined through itself.
    let main = "import limits;\nconst A: i64 = P + 1;\nconst N: i64 = M + M;\n\
        const P: i64 = limits.N;\nconst M: i64 = limits.N;\n\
        fn score() -> i64 {\n    if A != 13 { return 2; }\n    if N != 24 { return 3; }\n    return 1;\n}\n";
    assert_both("const_below_lib", main, lib, 1);
}

#[test]
fn a_constant_defined_through_itself_is_refused_by_name() {
    let itself = "is defined through itself: ";
    for (stem, consts, texts) in [
        ("self", "const A: i64 = A;\n", vec![("1", "`A` -> `A`")]),
        (
            "two",
            "const A: i64 = B + 1;\nconst B: i64 = A;\n",
            vec![("1", "`A` -> `B` -> `A`"), ("2", "`B` -> `A` -> `B`")],
        ),
        (
            "three",
            "const A: i64 = -B;\nconst N: i64 = A + 1;\nconst B: i64 = 2 * (C + 1);\n\
             const C: i64 = A;\n",
            vec![
                ("1", "`A` -> `B` -> `C` -> `A`"),
                ("3", "`B` -> `C` -> `A` -> `B`"),
                ("4", "`C` -> `A` -> `B` -> `C`"),
            ],
        ),
    ] {
        let main = format!("{consts}fn score() -> i64 {{\n    return A;\n}}\n");
        for (line, way) in texts {
            let name = &way[..3];
            let needle = format!("main.mind:{line}:1: error: const {name} {itself}{way}");
            let (status, log) = check(stem, &main);
            assert_eq!(status, Some(1), "{stem}: {log}");
            assert!(log.contains(&needle), "{stem}: {needle:?} is absent\n{log}");
        }
        let (ran, log) = eval_passes(&format!("const_cycle_{stem}"), &main, &[], 0);
        assert!(!ran, "{stem}: mindc test must refuse\n{log}");
        // The project build goes on after the diagnostic and stops in the lowering, as it did
        // before: no program, but not yet a typed refusal.
        if can_build() {
            let built = build_outcome(&format!("const_cycle_{stem}"), &main, &[]);
            assert!(!matches!(built, Outcome::Score(_)), "{stem}: no program");
        }
    }
}

/// The program has a value without the constant: the build accepts it and `mindc check` warns.
#[test]
fn a_cycle_that_nothing_reads_is_accepted_with_a_warning() {
    let read = "const N: i64 = 1;\nfn score() -> i64 { return N; }\n";
    for (stem, consts, line, way) in [
        ("self", "const A: i64 = A;\n", 1, "`A` -> `A`"),
        (
            "two",
            "const A: i64 = B;\nconst B: i64 = -A;\n",
            2,
            "`B` -> `A` -> `B`",
        ),
    ] {
        let main = format!("{consts}{read}");
        assert_build(&format!("const_cycle_unread_{stem}"), &main, &[], 1);
        let (status, log) = check(stem, &main);
        assert_eq!(status, Some(0), "{stem}: a warning is no error\n{log}");
        let text = format!("main.mind:{line}:1: warn");
        let through = format!("is defined through itself: {way}; no code of this file reads it");
        let found = log
            .lines()
            .any(|l| l.contains(&text) && l.contains(&through));
        assert!(found, "{stem}: {text:?} with {through:?} is absent\n{log}");
    }
    let (status, log) = check("none", read);
    assert_eq!(status, Some(0), "{log}");
    assert!(!log.contains("through itself"), "{log}");
}

/// The released compilers refuse this program: the value of `A` has two types there.
#[test]
fn a_cycle_that_was_refused_stays_refused() {
    let main = "const A: i64 = B + 1;\nconst B: i64 = A;\nfn score() -> i64 { return 1; }\n";
    let (status, log) = check("refused", main);
    assert_eq!(status, Some(1), "{log}");
    assert!(log.contains("`A` -> `B` -> `A`"), "{log}");
}

fn check(stem: &str, main: &str) -> (Option<i32>, String) {
    let dir = tempfile::tempdir().expect("a folder");
    let file = dir.path().join("main.mind");
    std::fs::write(&file, main).expect("write the program");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["check", "--no-fmt", "--no-lint"])
        .arg(&file)
        .output()
        .unwrap_or_else(|e| panic!("{stem}: run the check: {e}"));
    let log = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&log).into_owned(),
    )
}
