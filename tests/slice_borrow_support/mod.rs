//! Shared fixtures of the explicit-borrow slice tests: the stencil sources,
//! the project layouts and the `mindc` driver. This is a `tests/<dir>/mod.rs`
//! module, not a test target, so it compiles into each consumer.

#![allow(dead_code)]

// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

pub const FIXED_POINT_SRC: &str =
    "module fixed_point {\n    type Q16_16 = i32\n\n    export type Q16_16\n}\n";

/// A three-point stencil with an edge-repeat boundary; `{T}` is the element.
pub const LAP1_TEMPLATE: &str = r#"fn lap1(f: &[{T}], out: &mut [{T}], n: i64) -> i64 {
    let mut i: i64 = 0
    while i < n {
        let mut l: i64 = i - 1
        if l < 0 {
            l = 0
        }
        let mut r: i64 = i + 1
        if r >= n {
            r = n - 1
        }
        out[i] = f[l] + f[r] - f[i] - f[i]
        i = i + 1
    }
    return n
}
"#;

pub fn lap1(element: &str) -> String {
    LAP1_TEMPLATE.replace("{T}", element)
}

pub fn stencil_module() -> String {
    let mut text = String::from("import fixed_point;\n\nmodule stencil {\n");
    for line in lap1("fixed_point.Q16_16").lines() {
        text.push_str("    ");
        text.push_str(line);
        text.push('\n');
    }
    text.push_str("\n    export fn lap1\n}\n");
    text
}

/// The entry of the reproducer: a zeroed buffer, one store, one call.
pub fn repro_main(header: &str, element: &str, args: &str) -> String {
    format!(
        "import fixed_point;\nimport stencil;\n{header}\nfn main() -> i64 {{\n    let mut f: array<{element}> = vec_zeroed(4);\n    let mut out: array<{element}> = vec_zeroed(4);\n    f[1] = 65536;\n    stencil.lap1({args}, 4);\n    return out[1] as i64;\n}}\n"
    )
}

/// One file: the stencil on `i32` and an entry body between two buffers.
pub fn one_file(body: &str) -> String {
    format!(
        "{}\nfn main() -> i64 {{\n    let mut f: array<i32> = vec_zeroed(4);\n    let mut out: array<i32> = vec_zeroed(4);\n{body}    return out[1] as i64;\n}}\n",
        lap1("i32")
    )
}

pub fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
    fs::write(path, text).expect("write source");
}

pub fn manifest(name: &str, deps: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"mlir\"\n"
    )
}

/// One package holding `fixed_point`, `stencil` and the entry `main`.
pub fn project(root: &Path, main: &str) {
    write(root, "Mind.toml", &manifest("borrowargs", ""));
    write(root, "src/fixed_point.mind", FIXED_POINT_SRC);
    write(root, "src/stencil.mind", &stencil_module());
    write(root, "src/main.mind", main);
}

pub fn mindc(cwd: &Path, args: &[&str]) -> Output {
    let home = cwd.join(".home");
    fs::create_dir_all(&home).expect("home");
    Command::new(crate::common::mindc_bin())
        .args(args)
        .current_dir(cwd)
        .env(
            "MINDC_STD_DIR",
            format!("{}/std", env!("CARGO_MANIFEST_DIR")),
        )
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

pub fn combined(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

pub fn check(cwd: &Path, entry: &str) -> Output {
    mindc(cwd, &["check", "--no-fmt", "--no-lint", entry])
}
