// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Rows of a table of programs: each one prints one text on both back ends, or `mindc check` and
//! both builds refuse it by name.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use super::{gate, require_mindc, scratch_dir};

/// The other files of a program: the path without `.mind`, and the text.
pub type Files<'a> = &'a [(&'a str, &'a str)];

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";

fn text(out: &Output) -> String {
    let (said, errors) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(said),
        String::from_utf8_lossy(errors)
    )
}

fn write(row: &str, main: &str, files: Files) -> PathBuf {
    let dir = scratch_dir("name_rows").join(row);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("module folder");
        std::fs::write(path, text).expect("write the program");
    };
    put("Mind.toml", MANIFEST);
    put("main.mind", main);
    for (name, text) in files {
        put(&format!("{name}.mind"), text);
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    let command = command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

fn build(dir: &Path, backend: &str) -> (Output, PathBuf) {
    let exe = dir.join(format!("{backend}.bin"));
    let out = format!("--out={}", exe.display());
    let args = ["build", "--backend", backend, "--no-cache", &out];
    (mindc(dir, &args), exe)
}

/// What the image writes, its lines joined by one blank.
fn printed(row: &str, exe: &Path) -> String {
    let ran = Command::new("timeout").arg("20").arg(exe).output();
    let ran = ran.expect("run the image");
    assert_eq!(
        ran.status.code(),
        Some(0),
        "{row}: exit status\n{}",
        text(&ran)
    );
    let said = String::from_utf8(ran.stdout).expect("text output");
    said.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `mindc check` accepts the program, the MLIR image prints `want`, and the native build gives the
/// same text or refuses the program by name.
pub fn gives(row: &str, main: &str, files: Files, want: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    assert!(check.status.success(), "{row}: check\n{}", text(&check));
    let (out, exe) = build(&dir, "mlir");
    if gate::compiled(&format!("name_rows::{row}"), &out) {
        assert_eq!(printed(row, &exe), want, "{row}: the MLIR image");
    }
    let (out, exe) = build(&dir, "native");
    if exe.exists() {
        assert_eq!(printed(row, &exe), want, "{row}: the native image");
        return;
    }
    let said = text(&out);
    assert!(
        said.contains("error[backend-native]"),
        "{row}: native\n{said}"
    );
}

/// `mindc check` and both builds refuse the program, with no image. The check and the MLIR build
/// give `code` and `said`.
pub fn refused(row: &str, main: &str, files: Files, code: &str, said: &str) {
    let dir = write(row, main, files);
    let check = mindc(&dir, &["check", "--no-fmt"]);
    let log = text(&check);
    assert_eq!(check.status.code(), Some(1), "{row}: check\n{log}");
    for part in [code, said] {
        assert!(log.contains(part), "{row}: check: {part:?}\n{log}");
    }
    for backend in ["mlir", "native"] {
        let (out, exe) = build(&dir, backend);
        let log = text(&out);
        assert!(!out.status.success(), "{row}: {backend}\n{log}");
        assert!(!log.contains("panicked"), "{row}: {backend}\n{log}");
        assert!(!exe.exists(), "{row}: {backend}: an image\n{log}");
        for part in [code, said] {
            let has = backend == "native" || log.contains(part);
            assert!(has, "{row}: {backend}: {part:?}\n{log}");
        }
    }
}

/// No image of the program prints `wrong`.
pub fn never_gives(row: &str, main: &str, files: Files, wrong: &str) {
    let dir = write(row, main, files);
    for backend in ["mlir", "native"] {
        let (out, exe) = build(&dir, backend);
        if exe.exists() {
            assert_ne!(printed(row, &exe), wrong, "{row}: {backend}");
        } else {
            assert!(!out.status.success(), "{row}: {backend}\n{}", text(&out));
        }
    }
}

/// `mindc check` gives the warning `code` with `said`; with an empty `code` it gives none.
pub fn warned(row: &str, main: &str, files: Files, code: &str, said: &str) {
    let check = mindc(&write(row, main, files), &["check", "--no-fmt"]);
    let log = text(&check);
    assert!(check.status.success(), "{row}: check\n{log}");
    let named = ["private_item", "hidden_call"]
        .iter()
        .any(|w| log.contains(w));
    assert_eq!(named, !code.is_empty(), "{row}: a warning\n{log}");
    assert!(log.contains(code) && log.contains(said), "{row}\n{log}");
}

/// `mindc test` runs each test function of the program, and none fails.
pub fn tested(row: &str, main: &str, files: Files, count: usize) {
    let out = mindc(&write(row, main, files), &["test", "main.mind"]);
    let log = text(&out);
    assert!(out.status.success(), "{row}: mindc test\n{log}");
    let all = format!("{count} passed; 0 failed");
    assert!(log.contains(&all), "{row}: {all}\n{log}");
}

/// `mindc test` refuses the program with `code`, and no test runs.
pub fn test_refused(row: &str, main: &str, files: Files, code: &str) {
    let out = mindc(&write(row, main, files), &["test", "main.mind"]);
    let log = text(&out);
    assert!(!out.status.success() && log.contains(code), "{row}\n{log}");
    assert!(!log.contains("1 passed"), "{row}\n{log}");
}
