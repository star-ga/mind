// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Declarations with no code and the `unit` type on the native path.
//!
//! Rows: `tests/fixtures/native_lane_declarations/rows.tsv`. A row with a number
//! builds, and its image exits with that value. A row with a key stands one edit
//! away from such a program. The compiler builds many of them to a wrong value
//! when it gets them directly, so the host refuses each one by its key and
//! writes no artifact.
//!
//! The native construct table takes this file as its proof for `EnumDef`, `StructDef`
//! and `TraitDef`.

#![cfg(unix)]
#![cfg(all(feature = "std-surface", target_os = "linux", target_arch = "x86_64"))]

use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;

/// `(exit code of the build, its error text, exit value of the image)`.
/// Builds with the committed seed behind a shim that carries the lane mark, as
/// `native_lane_refusal_keys.rs` does, and the mark of a `let` with a scope of its own.
fn build(source: &str) -> (Option<i32>, String, Option<Option<i32>>) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = tempfile::tempdir().unwrap();
    let compiler = dir.path().join("marked-compiler.sh");
    let shim = b"#!/bin/sh\nexec \"$MIND_NATIVE_TEST_SEED\"\n# \x48\xb8nblane02\x48\xb8nbscope1\n";
    std::fs::write(&compiler, shim).unwrap();
    std::fs::set_permissions(&compiler, std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::write(dir.path().join("main.mind"), source).unwrap();
    let seed = repo.join("examples/mindc_mind/testdata/selfhost_loop/stage1.elf");
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["build", "main.mind", "--backend", "native"])
        .args(["--emit", "binary", "--out", "program"])
        .env("MINDC_NATIVE_ELF", &compiler)
        .env("MINDC_STD_DIR", repo.join("std"))
        .env("MIND_NATIVE_TEST_SEED", seed)
        .env_remove("MINDC_SO")
        .current_dir(dir.path())
        .output()
        .unwrap();
    let image = dir.path().join("program");
    let exit = image
        .exists()
        .then(|| Command::new(image).output().unwrap().status.code());
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    (out.status.code(), stderr, exit)
}

/// `(name, want, program)` of each row whose `want` is a key (`refused`) or a value.
fn rows(refused: bool) -> Vec<(&'static str, &'static str, String)> {
    let table = include_str!("fixtures/native_lane_declarations/rows.tsv");
    let rows: Vec<_> = table
        .lines()
        .filter(|line| !line.starts_with('#'))
        .map(|line| line.splitn(3, '\t').collect::<Vec<_>>())
        .filter(|row| {
            let code = row[1].starts_with("E2");
            (row[1] == "REFUSED" || row[1].starts_with("lane.") || code) == refused
        })
        .map(|row| (row[0], row[1], row[2].replace("\\n", "\n")))
        .collect();
    assert!(rows.len() > 30, "the table holds {} such rows", rows.len());
    rows
}

/// The text that a refusal with `key` holds. A key that is an error code is a refusal of the
/// type check, which stops the program before the lane reads it.
fn named(key: &str) -> String {
    match key {
        "REFUSED" => "unsupported construct".to_string(),
        code if code.starts_with("E2") => format!("error[type-check][{code}]"),
        _ => format!("outside candidate native-lane-v1 ({key})"),
    }
}

#[test]
fn an_admitted_declaration_builds_to_the_defined_value() {
    let mut errors = Vec::new();
    for (name, want, source) in rows(false) {
        let (code, stderr, exit) = build(&source);
        if code != Some(0) || exit != Some(want.parse().ok()) {
            errors.push(format!(
                "`{name}`: want {want}, got build {code:?}, image {exit:?}: {stderr}"
            ));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn a_near_shape_is_refused_by_its_key() {
    let mut errors = Vec::new();
    for (name, key, source) in rows(true) {
        let (code, stderr, exit) = build(&source);
        let exact = named(key);
        // A name that is declared two times stops the reader of the source, before a back end.
        let status = if key == "E2720" { 1 } else { 3 };
        if code != Some(status) || exit.is_some() || !stderr.contains(&exact) {
            errors.push(format!(
                "`{name}`: want exit {status} with `{exact}`, got build {code:?}, image {exit:?}: \
                 {stderr}"
            ));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

/// The five groups of programs that only the host stops. The compiler builds many of them to a
/// wrong value or a crash when it gets them directly. A group goes from this list in the change
/// that makes its programs right, with their values as rows.
const GROUPS: [(&str, &[(&str, &str)]); 5] = [
    (
        "a struct literal and a struct as a type",
        &[
            (
                "lane.source.top_level",
                "pub enum E { A, B } fn main() -> i64 { return 3; }",
            ),
            (
                "lane.type.named",
                "struct P { a: i64 } fn f(p: P) -> i64 { return p.a; } fn main() -> i64 { return 0; }",
            ),
            (
                "lane.source.struct",
                "struct P { a: i64, b: i64 } fn main() -> i64 { let p = P { a: 3, b: 4 }; return p.b; }",
            ),
        ],
    ),
    (
        "`==` on structs, enums with a payload, options and tuples",
        &[
            (
                "E2005",
                "struct P { a: i64 } fn f(p: P, q: P) -> i64 { if p == q { return 1; } return 0; } fn main() -> i64 { return 0; }",
            ),
            (
                "lane.type.generic",
                "fn f(p: Option<i64>, q: Option<i64>) -> i64 { if p == q { return 1; } return 0; } fn main() -> i64 { return f(Some(1), Some(1)); }",
            ),
            (
                "lane.source.tuple",
                "fn main() -> i64 { let p = (1, 2); let q = (1, 2); if p == q { return 1; } return 0; }",
            ),
            (
                "lane.source.array_element",
                "fn main() -> i64 { let a = [(1, 2), (3, 4)]; if a[0] == a[1] { return 1; } return 0; }",
            ),
        ],
    ),
    (
        "an array as a value: no stop at its end, and a copy shares its memory",
        &[
            (
                "lane.type.array",
                "fn f(a: [i64; 2]) -> i64 { return a[5]; } fn main() -> i64 { return f([1, 2]); }",
            ),
            (
                "lane.source.array_value",
                "fn main() -> i64 { let a = [1, 2]; let b = a; return b[1]; }",
            ),
            (
                "lane.type.slice",
                "fn f(s: [i64]) -> i64 { return s[5]; } fn main() -> i64 { return 0; }",
            ),
        ],
    ),
    (
        "an integer type of another width",
        &[
            (
                "lane.type.int_width",
                "fn main() -> i64 { let x: u8 = 200; return (x + 100) as i64; }",
            ),
            (
                "lane.binop.non_scalar",
                "fn f(x: i32) -> i64 { return (x * x) as i64; } fn main() -> i64 { return f(100000 as i32); }",
            ),
        ],
    ),
    (
        "a call that the profile does not know: a read past the end of a string",
        &[(
            "lane.call.unknown",
            "fn f(s: String) -> i64 { return string_get_byte(s, 9); } fn main() -> i64 { return f(\"abc\"); }",
        )],
    ),
];

#[test]
fn five_groups_of_programs_stay_refused() {
    let mut errors = Vec::new();
    for (group, programs) in GROUPS {
        for (key, source) in programs {
            let (code, stderr, exit) = build(source);
            let exact = named(key);
            if code != Some(3) || exit.is_some() || !stderr.contains(&exact) {
                errors.push(format!(
                    "{group}: want exit 3 with `{exact}`, got build {code:?}, image {exit:?}: {stderr}"
                ));
            }
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}
