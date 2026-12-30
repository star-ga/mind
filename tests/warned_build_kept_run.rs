// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A build of a program that gets a warning is kept, and the next build gives the warning again,
//! byte for byte, without a compile. No warning is lost: a moved project, another program or a
//! damaged record is a full build.
//!
//! Mutants that turn this red: the words are not written, or not given again; the folder of the
//! call counts; an object is kept although the words of one warning are missing.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test warned_build_kept_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{require_mindc, scratch_dir};

/// Two warnings of the type check, in one file and in another: a record in the place of another one
/// with the same layout.
const MAIN: &str = "import side;\n\nstruct A {\n    x: i64,\n}\n\nstruct B {\n    x: i64,\n}\n\n\
    fn of(a: A) -> i64 {\n    return a.x;\n}\n\nfn main() -> i64 {\n    let b = B { x: 40 };\n    \
    return of(b) + side.two();\n}\n";
const SIDE: &str = "struct C {\n    y: i64,\n}\n\nstruct D {\n    y: i64,\n}\n\n\
    fn of(c: C) -> i64 {\n    return c.y;\n}\n\npub fn two() -> i64 {\n    let d = D { y: 2 };\n    \
    return of(d);\n}\n";

fn project(name: &str) -> PathBuf {
    let dir = scratch_dir(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the folder");
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
        [build]\nentry = \"main.mind\"\nbackend = \"mlir\"\n";
    for (file, text) in [
        ("Mind.toml", manifest),
        ("main.mind", MAIN),
        ("side.mind", SIDE),
    ] {
        std::fs::write(dir.join(file), text).expect("write the project");
    }
    dir
}

/// Did the build find its object, and what does it say beside that line? The program gives `code`.
fn build(dir: &Path, code: i32) -> (bool, String) {
    let mut build = Command::new(require_mindc());
    build.args(["build", "--emit=binary", "--out=program"]);
    let out = build.current_dir(dir).output().expect("spawn mindc");
    let said = String::from_utf8(out.stderr).expect("the words");
    assert!(out.status.success(), "{said}");
    let ran = Command::new(dir.join("program")).status().expect("run");
    assert_eq!(ran.code(), Some(code), "{said}");
    let (hit, rest): (Vec<&str>, Vec<&str>) = said
        .split_inclusive('\n')
        .partition(|line| line.contains("[CACHE HIT]"));
    (!hit.is_empty(), rest.concat())
}

fn warnings(said: &str) -> usize {
    said.matches("warning[").count()
}

#[test]
fn a_kept_build_gives_its_warnings_again() {
    let dir = project("warned_build_kept");
    let (hit, first) = build(&dir, 42);
    assert!(!hit && warnings(&first) == 2, "{first}");
    for _ in 0..2 {
        assert_eq!(build(&dir, 42), (true, first.clone()));
    }
    // The words have full paths, so a call from another folder finds the object too.
    std::fs::create_dir_all(dir.join("sub")).expect("a folder");
    let mut call = Command::new(require_mindc());
    call.args(["build", "--emit=binary", "--out=../program"]);
    let out = call.current_dir(dir.join("sub")).output().expect("spawn");
    let said = String::from_utf8(out.stderr).expect("the words");
    assert!(
        said.contains("[CACHE HIT]") && warnings(&said) == 2,
        "{said}"
    );
    // A repaired program has no warning, and its next build none either.
    let repaired = MAIN.replace("let b = B { x: 40 };", "let b = A { x: 39 };");
    std::fs::write(dir.join("main.mind"), &repaired).expect("repair");
    let side = SIDE.replace("let d = D {", "let d = C {");
    std::fs::write(dir.join("side.mind"), side).expect("repair");
    for hit in [false, true] {
        let (found, said) = build(&dir, 41);
        assert!(found == hit && warnings(&said) == 0, "{said}");
    }
    // The first text again: its object is still there, with the words.
    std::fs::write(dir.join("main.mind"), MAIN).expect("write");
    std::fs::write(dir.join("side.mind"), SIDE).expect("write");
    assert_eq!(build(&dir, 42), (true, first));
}

#[test]
fn another_folder_or_a_damaged_record_is_a_full_build() {
    let dir = project("warned_build_moved");
    let (_, first) = build(&dir, 42);
    // The words hold the path of the project.
    let moved = dir.with_extension("moved");
    let _ = std::fs::remove_dir_all(&moved);
    std::fs::rename(&dir, &moved).expect("move the project");
    let (hit, said) = build(&moved, 42);
    let path = |dir: &Path| dir.display().to_string();
    assert!(!hit && warnings(&said) == 2, "{said}");
    assert_eq!(said, first.replace(&path(&dir), &path(&moved)));
    assert_eq!(build(&moved, 42), (true, said.clone()));

    let records = moved.join("target/cpu/debug/.cache/records");
    let mut damaged = 0;
    for record in std::fs::read_dir(records).expect("the records").flatten() {
        let text = std::fs::read_to_string(record.path()).expect("a record");
        if text.contains("the type `A`") {
            damaged += 1;
            std::fs::write(record.path(), text.replace("the type `A`", "the type `Z`"))
                .expect("damage it");
        }
    }
    assert!(damaged > 0, "no record holds the words");
    assert_eq!(build(&moved, 42), (false, said));
}
