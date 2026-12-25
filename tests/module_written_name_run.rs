// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `limits.K` beside `import limits` and `import sub.limits` is the `K` of the module that
//! declares it, of both the one of `limits`. Where the text does not say which module is
//! meant, the name is refused.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test module_written_name_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build, assert_refused, check, eval_passes};

/// `score()` is 1 when `test` holds; `own` is what the reader declares of the name.
fn program(imports: &str, own: &str, test: &str) -> String {
    let (top, inner) = match own {
        "const" => ("const K: i64 = 5", ""),
        "let" => ("", "let K: i64 = 5"),
        "closure" => (
            "",
            "let n: i64 = 5\n    let K = |n; x: i64| -> i64 { x + n }",
        ),
        _ => ("", ""),
    };
    format!(
        "{imports}
{top}
fn score() -> i64 {{
    {inner}
    if {test} {{ return 1 }}
    return 0
}}
"
    )
}

const BOTH: [(&str, &str); 2] = [
    ("limits", "pub const K: i64 = 7\n"),
    (
        "sub/limits",
        "pub const K: i64 = 9\npub const ZZ: i64 = 3\n",
    ),
];

#[test]
fn a_written_module_name_reads_that_module() {
    for (stem, imports) in [
        ("first", "import limits\nimport sub.limits"),
        ("last", "import sub.limits\nimport limits"),
    ] {
        // `ZZ` is a name of `sub.limits` alone.
        let test = "limits.K == 7 && sub.limits.K == 9 && limits.ZZ == 3";
        for own in ["const", "let", "closure"] {
            let main = program(imports, own, test);
            let stem = format!("written_{stem}_{own}");
            // `mindc test` runs no closure: the build alone.
            if own == "closure" {
                assert_build(&stem, &main, &BOTH, 1);
            } else {
                assert_both_true(&stem, &main, &BOTH);
            }
        }
    }
    // `mindc test` reads no alias: the build alone.
    let imports = "import limits\nimport sub.limits as sl";
    let main = program(imports, "closure", "limits.K == 7 && sl.K == 9");
    assert_build("written_alias", &main, &BOTH, 1);
}

#[test]
fn the_one_module_that_declares_the_name_is_meant() {
    let modules = [
        ("sub/limits", "pub const ZZ: i64 = 9\n"),
        ("other/limits", "pub const K: i64 = 55\n"),
    ];
    let imports = "import sub.limits\nimport other.limits";
    let main = program(imports, "const", "limits.K == 55 && limits.ZZ == 9");
    assert_both_true("written_one_declares", &main, &modules);
}

#[test]
fn a_name_of_two_modules_is_refused() {
    let sub = ("sub/limits", "pub const K: i64 = 9\n");
    let other = ("other/limits", "pub const K: i64 = 55\n");
    let none = [
        ("sub/limits", "pub const ZZ: i64 = 1\n"),
        ("other/limits", "pub const ZZ: i64 = 2\n"),
    ];
    let two = "`limits` names two modules, write the whole path";
    // Where neither module declares `K`, the check and the build say that, and `mindc test` still
    // names the two modules.
    let missing = "`limits.K`: name that its module does not export";
    let qualifier = "ambiguous evaluator import qualifier `limits`";
    for (stem, modules, code, needle, tested) in [
        ("both", [sub, other], "E2002", two, two),
        ("neither", none, "E6009", missing, qualifier),
    ] {
        let stem = format!("written_two_{stem}");
        let imports = "import sub.limits\nimport other.limits";
        let main = program(imports, "const", "limits.K == 9");
        assert_refused(&stem, &main, &modules, &[code, needle]);
        let (status, log) = check(&stem, &main, &modules);
        assert!(status != 0 && log.contains(needle), "{stem}: {log}");
        let (ok, log) = eval_passes(&stem, &main, &modules, 1);
        assert!(!ok && log.contains(tested), "{stem}: mindc test\n{log}");
    }
}
