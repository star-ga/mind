// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `[targets.<name>] target` that is not the host is refused on both build routes, names the
//! triple and writes no file. The native route did not read the triple: it wrote a Linux program
//! with status 0 for a Windows one. Mutant: without the `refuse_block` call of the native route
//! the first test is red.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!        --test foreign_triple_run`

#![cfg(all(
    unix,
    target_os = "linux",
    target_arch = "x86_64",
    feature = "std-surface"
))]

mod common;

use common::mindc_bin;
use std::path::Path;
use std::process::{Command, Output};

const PACKAGE: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";
const FOREIGN: &[&str] = &["x86_64-pc-windows-gnu", "aarch64-unknown-linux-gnu"];

fn project(triple: Option<&str>) -> tempfile::TempDir {
    let td = tempfile::tempdir().expect("tempdir");
    std::fs::create_dir_all(td.path().join("src")).expect("mkdir");
    let main = "fn main() -> i64 {\n    return 42;\n}\n";
    std::fs::write(td.path().join("src/main.mind"), main).expect("write");
    manifest(td.path(), triple);
    td
}

fn manifest(root: &Path, triple: Option<&str>) {
    let block = triple.map(|t| format!("[targets.cpu]\nbackend = \"cpu\"\ntarget = \"{t}\"\n"));
    let text = format!("{PACKAGE}{}", block.unwrap_or_default());
    std::fs::write(root.join("Mind.toml"), text).expect("write manifest");
}

fn build(root: &Path, args: &[&str]) -> Output {
    Command::new(mindc_bin())
        .arg("build")
        .args(args)
        .current_dir(root)
        .output()
        .expect("run mindc build")
}

fn refused(out: &Output, triple: &str, what: &str) {
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{what}: status 0\n{err}");
    assert!(
        err.contains(triple),
        "{what} does not name {triple}:\n{err}"
    );
}

#[test]
fn a_foreign_triple_writes_no_file() {
    for triple in FOREIGN {
        for backend in ["--backend=native", "--backend=mlir"] {
            let td = project(Some(triple));
            let kept = td.path().join("kept");
            std::fs::write(&kept, b"the file that was there").expect("write");
            for out in ["--out=kept", "--out=new"] {
                let result = build(td.path(), &[backend, out]);
                refused(&result, triple, backend);
            }
            refused(&build(td.path(), &[backend]), triple, backend);
            let same = std::fs::read(&kept).expect("read");
            assert_eq!(same, b"the file that was there", "{triple} {backend}");
            assert!(!td.path().join("new").exists(), "{triple} {backend}");
            assert!(
                !td.path().join("target/debug/p").exists(),
                "{triple} {backend}"
            );
        }
    }
}

/// The host build fills the cache; the manifest then asks for another system.
#[test]
fn a_cached_host_program_is_not_given_for_a_foreign_triple() {
    for backend in ["--backend=native", "--backend=mlir"] {
        let td = project(None);
        if !build(td.path(), &[backend, "--out=first"]).status.success() {
            assert_eq!(
                backend, "--backend=mlir",
                "the native build of the host failed"
            );
            continue;
        }
        manifest(td.path(), Some(FOREIGN[0]));
        refused(
            &build(td.path(), &[backend, "--out=second"]),
            FOREIGN[0],
            backend,
        );
        assert!(!td.path().join("second").exists(), "{backend}");
    }
}

#[test]
fn the_host_triple_builds_and_runs() {
    let td = project(Some("x86_64-unknown-linux-gnu"));
    let out = build(td.path(), &["--backend=native", "--out=app"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let status = Command::new(td.path().join("app")).status().expect("run");
    assert_eq!(status.code(), Some(42));
}
