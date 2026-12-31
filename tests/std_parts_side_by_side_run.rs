// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The objects of the std modules that a project links are made side by side. The image has the bytes
//! of a build where the parts end in the other order, and an error names the first part in the order
//! of the modules, also when a later one fails before it. No tool runs any more when `mindc` ends.
//!
//! Mutants that turn this red: the objects packed in the order in which they end; the error that
//! comes first in time; a thread without the symbol namespace of the build (`log` is then the name of
//! the C library).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test std_parts_side_by_side_run`

#![cfg(unix)]
#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{reported_artifact, require_mindc, scratch_dir};

const SOURCE: &str = "import std.detmath;\n\npub fn main() -> i64 {\n    \
    return (detmath.log(2.0) * 1000.0) as i64 - 651;\n}\n";

/// An executable and the shared library that a project gives without `--emit`.
const KINDS: [&[&str]; 2] = [&["--emit=binary", "--out=x"], &[]];

fn project(name: &str) -> PathBuf {
    let dir = scratch_dir(name);
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
        [build]\nentry = \"src/main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    std::fs::write(dir.join("src/main.mind"), SOURCE).expect("write source");
    dir
}

/// A `clang` that writes its start and its end to `log` and does `rows` (`case` rows on its words)
/// before the real one.
fn clang(dir: &Path, rows: &str) -> PathBuf {
    let real = std::env::var("CLANG").unwrap_or_else(|_| "clang".to_string());
    let log = dir.join("log");
    std::fs::write(&log, "").expect("empty log");
    let text = format!(
        "#!/bin/sh\necho start >> '{0}'\ntrap \"echo end >> '{0}'\" EXIT\n\
         case \"$*\" in\n{rows}\nesac\n'{real}' \"$@\"\n",
        log.display()
    );
    let path = dir.join("clang.sh");
    std::fs::write(&path, text).expect("write the tool");
    let mode = std::fs::Permissions::from_mode(0o755);
    std::fs::set_permissions(&path, mode).expect("make it a program");
    path
}

fn build(dir: &Path, kind: &[&str], clang: Option<&Path>) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(["build", "--backend=mlir", "--no-cache"]);
    command.args(kind).current_dir(dir);
    if let Some(clang) = clang {
        command.env("CLANG", clang);
    }
    command.output().expect("spawn mindc")
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    String::from_utf8_lossy(stdout).into_owned() + &String::from_utf8_lossy(stderr)
}

/// The number of `start` and of `end` lines when `mindc` has ended.
fn started_and_ended(dir: &Path) -> (usize, usize) {
    let log = std::fs::read_to_string(dir.join("log")).expect("the log");
    let count = |word| log.lines().filter(|line| *line == word).count();
    (count("start"), count("end"))
}

#[test]
fn the_image_does_not_know_which_part_ended_first() {
    for (at, kind) in KINDS.into_iter().enumerate() {
        let dir = project(&format!("std_parts_order_{at}"));
        let image = |out: &Output| {
            assert!(out.status.success(), "{kind:?}: {}", text(out));
            std::fs::read(dir.join(reported_artifact(out))).expect("the image")
        };
        let first = image(&build(&dir, kind, None));
        // The first parts are the last ones that end.
        let late = "*__std_detmath.o*) sleep 0.6;;\n*__std_detmath_arc.o*) sleep 0.4;;\n\
                    *__std_detmath_circle.o*) sleep 0.2;;";
        let tool = clang(&dir, late);
        let second = image(&build(&dir, kind, Some(&tool)));
        assert!(first == second, "{kind:?}: the images differ");
        let (started, ended) = started_and_ended(&dir);
        assert!(started > 9 && started == ended, "{started} and {ended}");
        if at == 0 {
            let run = Command::new(dir.join("x")).status().expect("run the image");
            assert_eq!(run.code(), Some(42));
        }
    }
}

#[test]
fn the_error_is_the_one_of_the_first_part() {
    for (at, kind) in KINDS.into_iter().enumerate() {
        let dir = project(&format!("std_parts_error_{at}"));
        let two = "*__std_detmath_arc.o*) sleep 0.5; echo 'no arc' >&2; exit 1;;\n\
                   *__std_detmath_circle.o*) echo 'no circle' >&2; exit 1;;";
        let tool = clang(&dir, two);
        let out = build(&dir, kind, Some(&tool));
        let said = text(&out);
        assert!(
            said.contains("std.detmath_arc: ") && said.contains("no arc"),
            "{kind:?}: {said}"
        );
        assert!(!said.contains("circle"), "{kind:?}: {said}");
        let (started, ended) = started_and_ended(&dir);
        assert!(started > 1 && started == ended, "{started} and {ended}");
    }
}
