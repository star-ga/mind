// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type alias or an enum declared in an imported module, on the native backend.
//!
//! Under a compiler with the `nbtyen01` mark the bridge proves that each
//! owner-bearing name has one declaration in the image (seat ruling row 183,
//! section 2.2), so the one bare-name table of both compilers is exact, and the
//! lane admits an alias of `i64`/`bool`, a payload-free enum (its tag word) and a
//! `match` on its qualified variants. The cases below have NO name collision; the
//! collisions are in `native_owner_bearing_names.rs`. The MLIR legs give the
//! values each program must produce, with each declaration bound to its owner.
//! Native acceptance is the same exit code as the MLIR leg.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod native_bridge_support;

use common::gate;
use native_bridge_support::{MINDC, Project, repo_path};
use std::process::Command;

const TARGET: &str = "native_imported_alias_enum_run";

const ALIAS_MODULE: &str =
    "type Word = i64;\n\npub fn twice(x: Word) -> Word {\n    return x + x;\n}\n";
const ALIAS_MAIN: &str = "import units;\n\nfn main() -> i64 {\n    return twice(21);\n}\n";
const ALIAS_ONE_FILE: &str = "type Word = i64;\n\nfn twice(x: Word) -> Word {\n    return x + x;\n}\n\n\
     fn main() -> i64 {\n    return twice(21);\n}\n";
const ALIAS_WANT: i32 = 42;

const ENUM_MODULE: &str = "pub enum Boundary {\n    Reflective,\n    Periodic,\n    Zero,\n}\n\n\
     pub fn code(b: Boundary) -> i64 {\n    match b {\n        Boundary.Reflective => 11,\n        \
     Boundary.Periodic => 22,\n        Boundary.Zero => 33,\n    }\n}\n";
const ENUM_MAIN: &str =
    "import edges;\n\nfn main() -> i64 {\n    return code(Boundary.Periodic);\n}\n";
const ENUM_WANT: i32 = 22;

/// `(label, files, exit code)`: one program as a project of its own.
type Program = (&'static str, Vec<(&'static str, String)>, i32);

fn programs() -> Vec<Program> {
    let one_file_enum = format!(
        "{}\nfn main() -> i64 {{\n    return code(Boundary.Periodic);\n}}\n",
        ENUM_MODULE.replace("pub ", "")
    );
    let mut all = vec![
        (
            "imported_alias",
            vec![
                ("src/units.mind", ALIAS_MODULE.to_string()),
                ("src/main.mind", ALIAS_MAIN.to_string()),
            ],
            ALIAS_WANT,
        ),
        (
            "imported_enum",
            vec![
                ("src/edges.mind", ENUM_MODULE.to_string()),
                ("src/main.mind", ENUM_MAIN.to_string()),
            ],
            ENUM_WANT,
        ),
        (
            "one_file_alias",
            vec![("src/main.mind", ALIAS_ONE_FILE.to_string())],
            ALIAS_WANT,
        ),
        (
            "one_file_enum",
            vec![("src/main.mind", one_file_enum)],
            ENUM_WANT,
        ),
    ];
    all.extend(more_programs());
    all
}

/// Each variant through an import, by both spellings of the value.
fn variant_main(variant: &str) -> String {
    format!("import edges;\n\nfn main() -> i64 {{\n    return code({variant});\n}}\n")
}

/// The programs of ruling section 5.2.
fn more_programs() -> Vec<Program> {
    let edges = || ("src/edges.mind", ENUM_MODULE.to_string());
    let user = |side: &str, v: &str| {
        format!("import edges;\n\npub fn {side}() -> i64 {{\n    return code(Boundary.{v});\n}}\n")
    };
    let mixed = |alias_at: &'static str, enum_at: &'static str| {
        let main = format!(
            "import {};\nimport {};\n\nfn main() -> i64 {{\n    \
             return twice(code(Boundary.Periodic)) - 2;\n}}\n",
            &alias_at[4..alias_at.len() - 5],
            &enum_at[4..enum_at.len() - 5]
        );
        vec![
            (alias_at, ALIAS_MODULE.to_string()),
            (enum_at, ENUM_MODULE.to_string()),
            ("src/main.mind", main),
        ]
    };
    vec![
        ("variant_reflective", vec![edges(), ("src/main.mind", variant_main("Boundary.Reflective"))], 11),
        ("variant_periodic", vec![edges(), ("src/main.mind", variant_main("Boundary::Periodic"))], 22),
        ("variant_zero", vec![edges(), ("src/main.mind", variant_main("Boundary.Zero"))], 33),
        (
            "alias_of_alias_across_modules",
            vec![
                ("src/base.mind", "type Base = i64;\n".to_string()),
                ("src/word.mind", ALIAS_MODULE.replace("= i64", "= Base")),
                ("src/main.mind", ALIAS_MAIN.replace("import units;", "import base;\nimport word;")),
            ],
            42,
        ),
        (
            "enum_used_by_two_importers",
            vec![
                edges(),
                ("src/left.mind", user("l", "Reflective")),
                ("src/right.mind", user("r", "Zero")),
                (
                    "src/main.mind",
                    "import left;\nimport right;\n\nfn main() -> i64 {\n    return l() + r();\n}\n"
                        .to_string(),
                ),
            ],
            44,
        ),
        ("alias_in_a_enum_in_z", mixed("src/a.mind", "src/z.mind"), 42),
        ("alias_in_z_enum_in_a", mixed("src/z.mind", "src/a.mind"), 42),
        (
            "bool_alias_and_let_annotations",
            vec![(
                "src/main.mind",
                "type Flag = bool;\ntype Word = i64;\n\nfn pos(x: Word) -> Flag {\n    return x > 0;\n}\n\n\
                 fn main() -> i64 {\n    let w: Word = 40;\n    if pos(w) {\n        return w + 2;\n    }\n    return 0;\n}\n"
                    .to_string(),
            )],
            42,
        ),
    ]
}

fn project(files: &[(&str, String)]) -> Project {
    let p = Project::new("ownerdecl");
    for (rel, text) in files {
        p.write(rel, text);
    }
    p
}

/// Build natively and run: `Ok(exit code)`, or `Err(build exit code, stderr)`.
fn native(files: &[(&str, String)]) -> Result<i32, (i32, String)> {
    let p = project(files);
    let (code, err, artifact) = p.build_native("src/main.mind");
    match artifact {
        Some(bytes) if code == 0 => Ok(native_bridge_support::run(&bytes)),
        _ => Err((code, err)),
    }
}

/// Build on MLIR and run: `Ok(exit code)`, or `Err(stderr)`.
fn mlir(files: &[(&str, String)]) -> Result<i32, String> {
    let p = project(files);
    let out = p.root().join("t");
    let built = Command::new(MINDC)
        .args(["build", "--backend", "mlir", "--no-cache", "--out"])
        .arg(&out)
        .current_dir(p.root())
        .env("MINDC_STD_DIR", repo_path("std"))
        .output()
        .expect("spawn mindc");
    if !built.status.success() {
        return Err(String::from_utf8_lossy(&built.stderr).into_owned());
    }
    let ran = Command::new(&out).status().expect("run artifact");
    Ok(ran.code().unwrap_or(-1))
}

/// Every program among `labels` whose native result is not its exit code.
fn native_misses(labels: &[&str]) -> Vec<String> {
    programs()
        .into_iter()
        .filter(|(label, _, _)| labels.contains(label))
        .filter_map(|(label, files, want)| match native(&files) {
            Ok(code) if code == want => None,
            Ok(code) => Some(format!("{label}: native exit {code}, want {want}")),
            Err((code, err)) => Some(format!("{label}: native build exit {code}\n{err}")),
        })
        .collect()
}

/// Row acceptance: an imported alias and an imported enum build natively and
/// give the MLIR values, with no collision anywhere in the image.
#[test]
fn imported_alias_and_enum_programs_build_and_run_natively() {
    let misses = native_misses(&["imported_alias", "imported_enum"]);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The second gate: the same declarations in ONE file, with no import at all.
#[test]
fn one_file_alias_and_enum_programs_build_and_run_natively() {
    let misses = native_misses(&["one_file_alias", "one_file_enum"]);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Ruling 5.2: each variant gives its own value, in both spellings; an alias of
/// an alias across two modules; one enum used by two importing modules; a bool
/// alias in signatures and `let` annotations.
#[test]
fn every_admitted_shape_builds_and_runs_natively() {
    let misses = native_misses(&[
        "variant_reflective",
        "variant_periodic",
        "variant_zero",
        "alias_of_alias_across_modules",
        "enum_used_by_two_importers",
        "bool_alias_and_let_annotations",
    ]);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// The same program with the module names swapped gives the same exit code.
#[test]
fn swapping_the_module_names_keeps_the_exit_code() {
    let misses = native_misses(&["alias_in_a_enum_in_z", "alias_in_z_enum_in_a"]);
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Two builds of one program write equal artifact bytes.
#[test]
fn two_builds_of_one_program_are_byte_equal() {
    let build = || {
        let (label, files, _) = programs().remove(1);
        let (code, err, bytes) = project(&files).build_native("src/main.mind");
        assert_eq!(code, 0, "{label}: {err}");
        bytes.expect("artifact")
    };
    assert_eq!(build(), build(), "the imported enum program");
}

/// The reference: each program runs on MLIR with its declarations bound to
/// their owners and gives the exit code the native acceptance asks for.
#[test]
fn every_program_runs_on_mlir_with_the_expected_exit_code() {
    if !mlir_tools_present() {
        return;
    }
    let misses: Vec<String> = programs()
        .into_iter()
        .filter_map(|(label, files, want)| match mlir(&files) {
            Ok(code) if code == want => None,
            Ok(code) => Some(format!("{label}: mlir exit {code}, want {want}")),
            Err(err) => Some(format!("{label}: mlir build failed\n{err}")),
        })
        .collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

fn mlir_tools_present() -> bool {
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = ["mlir-opt", "mlir-translate", "clang"]
        .iter()
        .all(|t| on_path(t));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}
