// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mid.vec_len(v)` where `mid` only imports the file that defines `vec_len`: the function of the
//! program answers, never the one of std or of the runtime support that has the same name. Each
//! argument is one that std's function takes too, so a call that reaches std still compiles: it
//! gives the value of std (1, 5 or 0) in the place of 30.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "imported_name_of_std_run";

/// A function of the program: its name, its parameter, and an argument for it.
const FUNCTIONS: [(&str, &str, &str); 4] = [
    ("vec_len", "v: i64", "vec_push(vec_new(), 5)"),
    ("string_len", "s: String", "\"abcde\""),
    ("is_dir_fd", "fd: i64", "0 - 1"),
    // std has no function of this name.
    ("row_len", "v: i64", "5"),
];

/// How `mid` imports `shapes`, what `main` imports, and the value of the program.
const IMPORTS: [(&str, &str, &str); 6] = [
    ("plain", "import shapes;", "import mid;"),
    (
        "plain_beside",
        "import shapes;",
        "import mid;\nimport shapes;",
    ),
    (
        "plain_std",
        "import shapes;",
        "import mid;\nimport std.vec;\nimport std.string;",
    ),
    ("public", "pub import shapes;", "import mid;"),
    (
        "public_beside",
        "pub import shapes;",
        "import mid;\nimport shapes;",
    ),
    (
        "public_std",
        "pub import shapes;",
        "import mid;\nimport std.vec;\nimport std.string;",
    ),
];

/// The status and the text of one command in `dir`.
fn run(program: &Path, dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(program).current_dir(dir).args(args).output();
    let out = out.expect("start the program");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// Each program, with its name and its folder. `more` stands at the end of `main.mind`.
fn programs(tag: &str, more: &str) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for (function, parameter, argument) in FUNCTIONS {
        for (form, given, top) in IMPORTS {
            let name = format!("{tag}_{function}_{form}");
            let dir = common::scratch_dir(TARGET).join(&name);
            std::fs::create_dir_all(dir.join("src")).expect("create the project");
            let write = |file: &str, text: &str| {
                common::scratch_src_in(&dir, file, text);
            };
            write(
                "Mind.toml",
                "[package]\nname = \"named\"\nversion = \"0.1.0\"\n",
            );
            write(
                "src/shapes.mind",
                &format!("pub fn {function}({parameter}) -> i64 {{\n    return 30\n}}\n"),
            );
            write(
                "src/mid.mind",
                &format!("{given}\n\npub fn one() -> i64 {{\n    return 1\n}}\n"),
            );
            write(
                "src/main.mind",
                &format!(
                    "{top}\n\nfn value() -> i64 {{\n    return mid.{function}({argument})\n}}\n\n\
                     fn main() -> i64 {{\n    return value()\n}}\n\n\
                     {more}"
                ),
            );
            out.push((name, dir));
        }
    }
    out
}

/// The value of each program that `backend` builds, and the text of each one that it refuses.
fn built(backend: &str) -> Vec<(String, Result<Option<i32>, String>)> {
    let build = |(name, dir): (String, PathBuf)| {
        let args = ["build", "--backend", backend, "--emit=binary", "--out=one"];
        let args = [&args[..], &["src/main.mind"]].concat();
        let (status, said) = run(&common::require_mindc(), &dir, &args);
        let value = (status == Some(0)).then(|| run(&dir.join("one"), &dir, &[]).0);
        (name, value.ok_or(said))
    };
    programs(backend, "").into_iter().map(build).collect()
}

#[test]
fn the_built_program_calls_the_function_of_the_program() {
    let mut wrong = Vec::new();
    for (name, result) in built("mlir") {
        match result {
            Ok(Some(30)) => {}
            Err(said) if common::gate::is_capability_gap(&said) => {
                return common::gate::skipped(TARGET, "no MLIR tools");
            }
            other => wrong.push(format!("{name}: {other:?}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The native build refuses a form that it does not take, and never gives another value.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_native_build_gives_the_same_value_or_names_what_it_refuses() {
    let mut wrong = Vec::new();
    for (name, result) in built("native") {
        match result {
            Ok(Some(30)) => {}
            Err(said) if said.contains("error[backend-native]") => {}
            other => wrong.push(format!("{name}: {other:?}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn mindc_test_gives_the_value_of_the_built_program() {
    let mut wrong = Vec::new();
    let claim = "#[test]\nfn the_value_is_right() {\n    assert(value() == 30, \"value\");\n}\n";
    for (name, dir) in programs("test", claim) {
        let (status, said) = run(&common::require_mindc(), &dir, &["test", "src/main.mind"]);
        if status != Some(0) || !said.contains("1 passed; 0 failed") {
            wrong.push(format!("{name}: {status:?} {said}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
