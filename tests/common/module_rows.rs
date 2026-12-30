// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Small projects for the rule that one module name means one file (`E2046`).

use crate::common::{gate, mindc_bin};
use std::fs;
use std::path::Path;
use std::process::{Command, Output};
use tempfile::TempDir;

/// `(path below the test folder, text)`, or where a link leads. `app` depends on `lib` by path.
pub type Files<'a> = &'a [(&'a str, &'a str)];

pub const ONE: &str = "pub fn wrap_one() -> i64 {\n    return 1;\n}\n";
pub const TWO: &str = "pub fn wrap_one() -> i64 {\n    return 2;\n}\n";
pub const EXTRA: &str = "pub fn extra() -> i64 {\n    return 9;\n}\n";

/// Each command that reads the program, from the folder of the project or of the workspace.
pub const COMMANDS: &[(&str, &[&str], i32)] = &[
    ("app", &["check", "--no-fmt", "--no-lint"], 1),
    ("app", &["check", "--no-fmt", "--no-lint", "."], 1),
    ("app", &["check", "--no-fmt", "src/main.mind"], 1),
    ("app", &["check", "--no-fmt", "--reporter", "json"], 1),
    (
        "app",
        &["build", "--backend", "mlir", "--no-cache", "--out", "t"],
        1,
    ),
    ("app", &["build", "--backend", "native", "--out", "t"], 3),
    ("app", &["run", "--backend", "mlir"], 1),
    ("app", &["test"], 1),
    (".", &["build", "--backend", "mlir", "--package", "app"], 1),
    (".", &["test", "--package", "app"], 1),
];

/// A program with `imports` whose `main` and whose test read `value`.
pub fn main_of(imports: &[&str], value: &str) -> String {
    let imports: String = imports.iter().map(|i| format!("import {i};\n")).collect();
    format!(
        "{imports}\nfn main() -> i64 {{\n    return {value};\n}}\n\n#[test]\nfn reads() -> i64 {{\n    \
         return {value} * 0;\n}}\n"
    )
}

pub fn made(files: Files, links: Files) -> TempDir {
    let td = TempDir::new().expect("tempdir");
    let base = td.path();
    let put = |rel: &str, text: &str| {
        let path = base.join(rel);
        fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        fs::write(path, text).expect("write");
    };
    let has_lib = files.iter().any(|(rel, _)| rel.starts_with("lib/"));
    let on_lib = "[dependencies]\nlib = { path = \"../lib\" }\n\n";
    let manifest = |name: &str, deps: &str| {
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \
             \"src/main.mind\"\n"
        )
    };
    put("Mind.toml", "[workspace]\nmembers = [\"app\"]\n");
    put(
        "app/Mind.toml",
        &manifest("app", if has_lib { on_lib } else { "" }),
    );
    if has_lib {
        put("lib/Mind.toml", &manifest("lib", ""));
        put(
            "lib/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        );
    }
    for (rel, text) in files {
        put(rel, text);
    }
    for (link, target) in links {
        let link = base.join(link);
        fs::create_dir_all(link.parent().expect("a folder")).expect("folder");
        std::os::unix::fs::symlink(target, link).expect("link");
    }
    fs::create_dir_all(base.join("home")).expect("home");
    if has_lib {
        let lock = mindc(base, "app", &["lock"]);
        assert!(lock.status.success(), "{}", log(&lock));
    }
    td
}

pub fn mindc(base: &Path, dir: &str, args: &[&str]) -> Output {
    Command::new(mindc_bin())
        .args(args)
        .current_dir(base.join(dir))
        .env("HOME", base.join("home"))
        .env("XDG_CACHE_HOME", base.join("home/.cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

pub fn log(out: &Output) -> String {
    let texts = [&out.stdout, &out.stderr];
    texts.map(|text| String::from_utf8_lossy(text)).concat()
}

/// Each command refuses the project with the code and each of `needles`, and writes no program.
#[track_caller]
pub fn refused(files: Files, needles: &[&str]) {
    refused_with(files, &[], needles);
}

#[track_caller]
pub fn refused_with(files: Files, links: Files, needles: &[&str]) {
    let td = made(files, links);
    for (dir, args, status) in COMMANDS {
        let out = mindc(td.path(), dir, args);
        let text = log(&out);
        assert_eq!(out.status.code(), Some(*status), "{args:?}\n{text}");
        let clean = !text.contains("panicked") && !td.path().join("app/t").exists();
        assert!(clean, "{args:?}\n{text}");
        for needle in ["E2046"].iter().chain(needles) {
            assert!(
                text.contains(needle),
                "{needle:?} is absent: {args:?}\n{text}"
            );
        }
    }
}

/// `check` takes the project, and the program of the MLIR back end ends with `expected`.
#[track_caller]
pub fn gives(files: Files, links: Files, expected: i32) {
    let td = made(files, links);
    for (dir, args, _) in &COMMANDS[..3] {
        let out = mindc(td.path(), dir, args);
        assert!(out.status.success(), "{args:?}\n{}", log(&out));
    }
    let (dir, args, _) = COMMANDS[4];
    let out = mindc(td.path(), dir, args);
    if !gate::compiled("module_rows", &out) {
        return;
    }
    assert!(out.status.success(), "{}", log(&out));
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(expected), "{}", log(&out));
}

/// The manifest of `app` with the source files `list`.
// Several test programs share this file, and not each one calls it.
#[allow(dead_code)]
pub fn listed(list: &[&str]) -> String {
    let list: Vec<String> = list.iter().map(|file| format!("\"{file}\"")).collect();
    format!(
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n\n\
         [targets.cpu]\nbackend = \"cpu\"\nsources = [{}]\n",
        list.join(", ")
    )
}
