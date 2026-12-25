// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two inputs of one build with the same file stem give two object files.
//!
//! `geo/mod.mind` next to `net/mod.mind`, or two declared C sources `util.c`, wrote one
//! object over the other, and the build then failed at the link.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test project_object_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_refused};
use common::{gate, require_mindc, scratch_dir};
use std::process::Command;

#[test]
fn two_modules_in_files_of_one_name_both_link() {
    assert_both(
        "two_mod_files",
        "import geo;\nimport net;\nfn score() -> i64 {\n    return geo.area(3) * 10 + net.port(4);\n}",
        &[
            ("geo/mod", "pub fn area(x: i64) -> i64 { return x * x; }\n"),
            ("net/mod", "pub fn port(x: i64) -> i64 { return x + 8; }\n"),
        ],
        102,
    );
}

#[test]
fn two_c_sources_of_one_name_both_link() {
    let dir = scratch_dir("object_names").join("two_c_sources");
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    for folder in ["c/a", "c/b"] {
        std::fs::create_dir_all(dir.join(folder)).expect("source folder");
    }
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write project");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\n\
         [targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"c/a/util.c\", \"c/b/util.c\"]\n",
    );
    put("c/a/util.c", "long fa(long x) { return x + 1; }\n");
    put("c/b/util.c", "long fb(long x) { return x + 2; }\n");
    put(
        "main.mind",
        "extern \"C\" {\n    fn fa(x: i64) -> i64;\n    fn fb(x: i64) -> i64;\n}\n\
         fn main() -> i64 {\n    return fa(1) * 10 + fb(1);\n}\n",
    );
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled("project_object_names::two_c_sources", &out) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    assert_eq!(ran.status.code(), Some(23), "both C sources are linked");
}

#[test]
fn a_main_in_a_module_block_of_a_sibling_is_a_second_entry() {
    assert_refused(
        "module_block_main",
        "import helper;\nfn score() -> i64 {\n    return helper.two();\n}",
        &[(
            "helper",
            "pub fn two() -> i64 { 2 }\n\nmodule tool {\n    pub fn main() -> i64 { 1 }\n}\n",
        )],
        &["fn main", "helper.mind"],
    );
}
