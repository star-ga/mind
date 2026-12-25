// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Inputs that no part of the program needs do not stop a build or change its value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test project_quiet_inputs_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use common::{gate, require_mindc, scratch_dir};

const APP: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                   [build]\nentry = \"src/main.mind\"\n";
const TWELVE: &str = "fn main() -> i64 {\n    return 12;\n}\n";
const BESIDE_GIT: &str = "\n[dependencies]\nhelper = { git = \"https://example.invalid/helper\", \
                          rev = \"0123456789012345678901234567890123456789\", path = \"../lib\" }\n";

/// The files of one case in a folder of its own. The project is in `app`.
fn case(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("project_quiet_inputs").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("app/.git")).expect("project boundary");
    for (path, text) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    dir.join("app")
}

/// The MLIR build to `p.bin`, then its exit status. `None` when nothing was compiled.
fn exit_of(dir: &Path, label: &str) -> Option<i32> {
    let exe = dir.join("p.bin");
    let out = format!("--out={}", exe.display());
    let built = build(dir, &["build", "--backend", "mlir", &out, "--no-cache"]);
    if !gate::compiled(&format!("project_quiet_inputs::{label}"), &built) {
        return None;
    }
    Command::new(&exe).status().expect("run").code()
}

fn build(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

/// The warning for a dependency with both keys says which of them a build reads.
fn says_which_key_is_read(dir: &Path) {
    let out = format!("--out={}", dir.join("w.bin").display());
    let built = build(dir, &["build", "--backend", "mlir", &out, "--no-cache"]);
    let said = String::from_utf8_lossy(&built.stderr);
    let text = "dependency `helper`: `path` is used for a module that only it gives, else `git`";
    assert!(said.contains(text), "{said}");
}

#[test]
fn an_absent_folder_beside_git_stops_nothing() {
    let manifest = format!("{APP}{BESIDE_GIT}");
    let dir = case(
        "absent_folder",
        &[("app/Mind.toml", &manifest), ("app/src/main.mind", TWELVE)],
    );
    says_which_key_is_read(&dir);
    if let Some(code) = exit_of(&dir, "absent_folder") {
        assert_eq!(code, 12);
    }
}

#[test]
fn a_folder_that_nothing_imports_wants_no_lock() {
    let manifest = format!("{APP}{BESIDE_GIT}");
    let dir = case(
        "unused_folder",
        &[
            ("app/Mind.toml", &manifest),
            ("app/src/main.mind", TWELVE),
            ("lib/Mind.toml", APP),
            (
                "lib/src/helper.mind",
                "pub fn cap() -> i64 {\n    return 1;\n}\n",
            ),
            ("lib/src/main.mind", TWELVE),
        ],
    );
    says_which_key_is_read(&dir);
    if let Some(code) = exit_of(&dir, "unused_folder") {
        assert_eq!(code, 12);
    }
}

const WORD: &str = "pub fn word() -> i64 {\n    return 8;\n}\n";
const OTHER: &str = "pub fn word() -> i64 {\n    return 4;\n}\n";
const BY_NAME: &str = "use layout;\n\nfn main() -> i64 {\n    return word();\n}\n";

#[test]
fn a_file_below_a_nested_target_folder_makes_no_name_ambiguous() {
    let dir = case(
        "nested_target_twin",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", BY_NAME),
            ("app/src/arch/layout.mind", WORD),
            ("app/src/arch/target/layout.mind", OTHER),
            ("app/src/arch/target/broken.mind", "fn broken( {\n"),
        ],
    );
    let outside = dir.join("src/arch/target/out.mind");
    std::os::unix::fs::symlink("/nonexistent/out.mind", outside).expect("link");
    if let Some(code) = exit_of(&dir, "nested_target_twin") {
        assert_eq!(code, 8);
    }
}

#[test]
fn a_nested_target_folder_of_a_dependency_makes_no_name_ambiguous() {
    let manifest = format!("{APP}\n[dependencies]\nhelper = {{ path = \"../lib\" }}\n");
    let dir = case(
        "nested_target_dependency",
        &[
            ("app/Mind.toml", &manifest),
            ("app/src/main.mind", BY_NAME),
            ("lib/Mind.toml", APP),
            ("lib/src/arch/layout.mind", WORD),
            ("lib/src/arch/target/layout.mind", OTHER),
            ("lib/src/main.mind", TWELVE),
        ],
    );
    let locked = build(&dir, &["lock"]);
    assert!(locked.status.success(), "{locked:?}");
    if let Some(code) = exit_of(&dir, "nested_target_dependency") {
        assert_eq!(code, 8);
    }
}

#[test]
fn a_host_program_beside_a_shared_library_is_not_compiled_into_it() {
    let manifest = format!(
        "{APP}\n[exports]\nc_abi = [\"twice\"]\n\n[targets.cpu]\nbackend = \"cpu\"\n\
         native_sources = [\"host.c\"]\n"
    );
    let dir = case(
        "host_program",
        &[
            ("app/Mind.toml", &manifest),
            (
                "app/src/main.mind",
                "pub fn twice(x: i64) -> i64 {\n    return x * 2;\n}\n",
            ),
            (
                "app/host.c",
                "#include \"host_config.h\"\nint main(void) { return HOST_ARG; }\n",
            ),
        ],
    );
    let out = format!("--out={}", dir.join("p.so").display());
    let args = [
        "build",
        "--backend",
        "mlir",
        "--emit",
        "cdylib",
        &out,
        "--no-cache",
    ];
    let built = build(&dir, &args);
    if gate::compiled("project_quiet_inputs::host_program", &built) {
        let said = String::from_utf8_lossy(&built.stderr);
        assert!(
            said.contains("note[build]") && said.contains("host.c"),
            "{said}"
        );
    }
}

#[test]
fn a_hidden_module_is_a_source_and_a_hidden_file_that_is_none_is_left_out() {
    let dir = case(
        "hidden_module",
        &[
            ("app/Mind.toml", APP),
            (
                "app/src/main.mind",
                "fn main() -> i64 {\n    return hid();\n}\n",
            ),
            (
                "app/src/.gen.mind",
                "pub fn hid() -> i64 {\n    return 3;\n}\n",
            ),
            // A file that does not parse, a file that is no text and a copy of the entry.
            ("app/src/.old.mind", "fn broken( {\n"),
            ("app/src/._main.mind", "\u{0}\u{5}\u{16}\u{7}"),
            (
                "app/src/.main.copy.mind",
                "fn main() -> i64 {\n    return 9;\n}\n",
            ),
        ],
    );
    let lock = dir.join("src/.#main.mind");
    std::os::unix::fs::symlink("user@host.1:1", lock).expect("link");
    if let Some(code) = exit_of(&dir, "hidden_module") {
        assert_eq!(code, 3);
    }
}

#[test]
fn a_runtime_name_in_a_c_file_does_not_take_the_file_into_a_shared_library() {
    let manifest = format!(
        "{APP}\n[exports]\nc_abi = [\"run\"]\n\n[targets.cpu]\nbackend = \"cpu\"\n\
         native_sources = [\"x.c\"]\n"
    );
    let dir = case(
        "runtime_name_in_c",
        &[
            ("app/Mind.toml", &manifest),
            (
                "app/src/main.mind",
                "pub fn run() -> i64 {\n    let a: i64 = __mind_alloc(8);\n    \
                 __mind_store_i64(a, 3);\n    return __mind_load_i64(a);\n}\n",
            ),
            ("app/x.c", "long __mind_alloc(long n) { return 0; }\n"),
        ],
    );
    let out = format!("--out={}", dir.join("p.so").display());
    let args = [
        "build",
        "--backend",
        "mlir",
        "--emit",
        "cdylib",
        &out,
        "--no-cache",
    ];
    let built = build(&dir, &args);
    if gate::compiled("project_quiet_inputs::runtime_name_in_c", &built) {
        let said = String::from_utf8_lossy(&built.stderr);
        assert!(built.status.success(), "{said}");
        assert!(
            said.contains("note[build]") && said.contains("x.c"),
            "{said}"
        );
    }
}
