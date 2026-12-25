// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check <folder>` says of a file with a type error what `mindc check <file>` says.
//!
//! Where two files declare a type of one name, the folder form read the type `Color` of a file as
//! the one of its import, so a good use was E2001; and `core.index(3)` of a module `app.core` had
//! the result of the `index` of std.json (E2005). The file form and the build read both rightly. A
//! wrong use stays an error in both forms.

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

use std::fs;
use std::path::Path;
use std::process::Command;

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";

const A: &str = "\
pub enum Color {
    Red,
    Blue,
}

pub struct Size {
    w: i64,
}

pub const FIRST: Color = Color::Blue;

pub fn rank(c: Color) -> i64 {
    return match c {
        Color::Red => 1,
        Color::Blue => 2,
    };
}
";

/// Its own `Color` and `Size`; `USE` stands for the value of the last line.
const MAIN: &str = "\
import a;

enum Color {
    Blue,
    Red,
}

struct Size {
    h: i64,
}

fn own(c: Color, s: Size) -> i64 {
    return match c {
        Color::Blue => 10 + s.h,
        Color::Red => 20 + s.h,
    };
}

fn main() -> i64 {
    let c: Color = Color::Blue;
    let s: Size = Size { h: 0 };
    return USE;
}
";

/// The status and the output of `mindc check <path>` for a package whose last line gives `value`.
fn check(root: &Path, value: &str, path: &str) -> (Option<i32>, String) {
    let main = MAIN.replace("USE", value);
    check_files(root, &[("a.mind", A), ("main.mind", main.as_str())], path)
}

fn check_files(root: &Path, files: &[(&str, &str)], path: &str) -> (Option<i32>, String) {
    fs::write(root.join("Mind.toml"), MANIFEST).unwrap();
    for (name, text) in files {
        let file = root.join("src").join(name);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, text).unwrap();
    }
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .current_dir(root)
        .args(["check", "--no-fmt", path])
        .output()
        .expect("spawn mindc check");
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    (out.status.code(), text)
}

#[test]
fn a_file_keeps_its_own_type_beside_one_of_its_import() {
    let dir = tempfile::tempdir().unwrap();
    for value in ["own(c, s)", "own(c, s) + a.rank(a.FIRST)"] {
        for path in ["src/main.mind", "src", "."] {
            let (code, text) = check(dir.path(), value, path);
            assert_eq!((code, text.as_str()), (Some(0), ""), "{value} {path}");
        }
    }
}

#[test]
fn a_wrong_type_is_an_error_in_both_forms() {
    let dir = tempfile::tempdir().unwrap();
    for value in ["own(s, s)", "a.rank(s)"] {
        for path in ["src/main.mind", "src"] {
            let (code, text) = check(dir.path(), value, path);
            assert_eq!(code, Some(1), "{value} {path}: {text}");
            assert!(text.contains("::E2001]"), "{value} {path}: {text}");
        }
    }
}

/// `use_of` is the value that `main` gives, in a file that imports `app.core` and std.json.
fn beside_std_json(use_of: &str) -> String {
    format!("import app.core;\nimport std.json;\n\nfn main() -> i64 {{\n    return {use_of};\n}}\n")
}

#[test]
fn a_function_of_a_module_keeps_its_result_beside_one_of_std() {
    let dir = tempfile::tempdir().unwrap();
    let core = "pub fn index(x: i64) -> i64 {\n    return x + 15;\n}\n";
    for path in ["src/main.mind", "src", "."] {
        let good = beside_std_json("core.index(3) * 2");
        let files = [("app/core.mind", core), ("main.mind", good.as_str())];
        let (code, text) = check_files(dir.path(), &files, path);
        assert_eq!((code, text.as_str()), (Some(0), ""), "{path}");
        let wrong = beside_std_json("core.index(3) * missing");
        let files = [("app/core.mind", core), ("main.mind", wrong.as_str())];
        let (code, text) = check_files(dir.path(), &files, path);
        assert_eq!(code, Some(1), "{path}: {text}");
        assert!(text.contains("E2002"), "{path}: {text}");
    }
}
