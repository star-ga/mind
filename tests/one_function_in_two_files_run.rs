// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two files of one program that both give out a function of one name do not link. The text names
//! the function and both files, and what to do; the message of the linker alone names objects.
//!
//! Mutant, it turns the refusals red: `same_function::text` that finds nothing.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[allow(dead_code)]
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;

const MAIN: &str = "app/src/main.mind";
const BUILD: &[&str] = &["build", "--backend", "mlir", "--no-cache", "--out", "t"];
const OBJECT: &[&str] = &[
    "build",
    "--backend",
    "mlir",
    "--no-cache",
    "--emit",
    "object",
    "--out",
    "t",
];

fn list(files: &[&str]) -> String {
    let files: Vec<String> = files.iter().map(|file| format!("\"src/{file}\"")).collect();
    format!(
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n\n\
         [targets.cpu]\nbackend = \"cpu\"\nsources = [{}]\n",
        files.join(", ")
    )
}

/// The build of `main` and `second`, a file with this name, both in the list.
fn built(args: &[&str], second: &str, main: &str, text: &str) -> (Option<i32>, String) {
    let (path, list) = (format!("app/src/{second}"), list(&["main.mind", second]));
    let files = [
        (MAIN, main),
        (path.as_str(), text),
        ("app/Mind.toml", &list),
    ];
    let td = made(&files, &[]);
    let out = mindc(td.path(), "app", args);
    if !out.status.success() {
        assert!(!td.path().join("app/t").exists(), "{}", log(&out));
        return (None, log(&out));
    }
    let ran = std::process::Command::new(td.path().join("app/t")).status();
    (ran.expect("run").code(), log(&out))
}

const OWN: &str = "pub fn h() -> i64 {\n    return 5;\n}\nfn main() -> i64 {\n    return h();\n}\n";

#[test]
fn a_function_that_two_files_give_out_is_named_with_both() {
    let all = ["lib.mind", "mod.mind", "other.mind"].map(|second| (BUILD, second));
    for (args, second) in all
        .into_iter()
        .chain([(OBJECT, "lib.mind"), (OBJECT, "other.mind")])
    {
        let (status, said) = built(args, second, OWN, "pub fn h() -> i64 {\n    return 9;\n}\n");
        assert_eq!(status, None, "{second}\n{said}");
        let file = format!("src/{second}`");
        for needle in ["the function `h`", "src/main.mind`", &file, "another name"] {
            assert!(said.contains(needle), "{second}: {needle}\n{said}");
        }
    }
}

/// The twins: a private function beside a public one, and two functions with two names, link.
#[test]
fn two_files_with_other_functions_link() {
    for second in ["lib.mind", "other.mind"] {
        let own = OWN.replace("pub fn", "fn");
        let (status, said) = built(
            BUILD,
            second,
            &own,
            "pub fn h() -> i64 {\n    return 9;\n}\n",
        );
        assert_eq!(status, Some(5), "{second}\n{said}");
        let (status, said) = built(
            BUILD,
            second,
            OWN,
            "pub fn k() -> i64 {\n    return 9;\n}\n",
        );
        assert_eq!(status, Some(5), "{second}\n{said}");
    }
}
