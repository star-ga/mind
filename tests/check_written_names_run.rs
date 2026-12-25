// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check` for a name that is written with its module, where the bare name says nothing
//! because two modules declare it. The folder form and the file form both answer, and the clean
//! cases stand beside a refused one.

#![cfg(feature = "cross-module-imports")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(base: &Path, name: &str, deps: &str) {
    let text = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n{deps}"
    );
    write(base, &format!("{name}/Mind.toml"), &text);
}

/// Exit code and whole output of `mindc <args>` in `dir`.
fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .current_dir(dir)
        .args(args)
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    (out.status.code(), text)
}

/// The package `<base>/app` with `files`.
fn package(base: &Path, files: &[(&str, &str)]) -> PathBuf {
    manifest(base, "app", "");
    let app = base.join("app");
    for (rel, text) in files {
        write(&app, rel, text);
    }
    app
}

fn clean(app: &Path) {
    for args in [&["check"][..], &["check", "src/main.mind"][..]] {
        let (code, text) = mindc(app, args);
        assert_eq!(code, Some(0), "{args:?}: {text}");
    }
}

fn refused(app: &Path, finding: &str) {
    for args in [&["check"][..], &["check", "src/main.mind"][..]] {
        let (code, text) = mindc(app, args);
        assert_eq!(code, Some(1), "{args:?}: {text}");
        assert!(text.contains(finding), "{args:?}: {text}");
    }
}

const THREE: &str = "pub const MAX: i64 = 3;\n";
const FOUR: &str = "pub const MAX: i64 = 4;\n";

#[test]
fn a_constant_of_a_name_that_two_modules_declare() {
    let td = TempDir::new().unwrap();
    let main = "import a;\nimport b;\n\nfn main() -> i64 {\n    a.MAX * 10 + b.MAX\n}\n";
    let files = [
        ("src/a.mind", THREE),
        ("src/b.mind", FOUR),
        ("src/main.mind", main),
    ];
    clean(&package(td.path(), &files));
}

#[test]
fn a_constant_behind_a_path_of_two_words() {
    let td = TempDir::new().unwrap();
    let main = "import a.b;\nimport b;\n\nfn main() -> i64 {\n    b.MAX * 10 + a.b.MAX\n}\n";
    let files = [
        ("src/a/b.mind", THREE),
        ("src/b.mind", FOUR),
        ("src/main.mind", main),
    ];
    clean(&package(td.path(), &files));
}

#[test]
fn a_constant_that_the_written_module_does_not_have() {
    let td = TempDir::new().unwrap();
    let main = "import a;\nimport b;\nimport c;\n\nfn main() -> i64 {\n    c.MAX\n}\n";
    let files = [
        ("src/a.mind", THREE),
        ("src/b.mind", FOUR),
        ("src/c.mind", "pub const OTHER: i64 = 5;\n"),
        ("src/main.mind", main),
    ];
    refused(&package(td.path(), &files), "E2");
}
