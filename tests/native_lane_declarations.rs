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
/// `native_lane_refusal_keys.rs` does.
fn build(source: &str) -> (Option<i32>, String, Option<Option<i32>>) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = tempfile::tempdir().unwrap();
    let compiler = dir.path().join("marked-compiler.sh");
    let shim = b"#!/bin/sh\nexec \"$MIND_NATIVE_TEST_SEED\"\n# \x48\xb8nblane02\n";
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
        .filter(|row| row[1].starts_with("lane.") == refused)
        .map(|row| (row[0], row[1], row[2].replace("\\n", "\n")))
        .collect();
    assert!(rows.len() > 30, "the table holds {} such rows", rows.len());
    rows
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
        let exact = format!("outside candidate native-lane-v1 ({key})");
        if code != Some(3) || exit.is_some() || !stderr.contains(&exact) {
            errors.push(format!(
                "`{name}`: want exit 3 with `{exact}`, got build {code:?}, image {exit:?}: {stderr}"
            ));
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}
