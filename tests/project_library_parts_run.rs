// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A shared library is made of the same modules as the executable of its project, or the build
//! stops with a name. A C file that it leaves out is named.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test project_library_parts_run`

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
use libloading::Library;

const APP: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                   [build]\nentry = \"src/main.mind\"\n\n[exports]\nc_abi = [\"run\"]\n";
const VEC: &str = include_str!("../std/vec.mind");

/// The files of one case in a folder of its own. The project is in `app`.
fn case(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("project_library_parts").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("app/.git")).expect("project boundary");
    for (path, text) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    dir.join("app")
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn said(out: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// The build of `emit` to `file` in `dir`.
fn build(dir: &Path, emit: &str, file: &str) -> Output {
    let out = format!("--out={}", dir.join(file).display());
    let emit = format!("--emit={emit}");
    mindc(
        dir,
        &["build", "--backend", "mlir", "--no-cache", &emit, &out],
    )
}

/// The exit status of the executable. `None` when nothing was compiled.
fn exit_of(dir: &Path, label: &str) -> Option<i32> {
    let built = build(dir, "binary", "p.bin");
    if !gate::compiled(&format!("project_library_parts::{label}"), &built) {
        return None;
    }
    assert!(built.status.success(), "{}", said(&built));
    Command::new(dir.join("p.bin"))
        .status()
        .expect("run")
        .code()
}

/// `run(x)` of the shared library. `None` when nothing was compiled.
fn library_gives(dir: &Path, label: &str, x: i64) -> Option<i64> {
    let built = build(dir, "cdylib", "p.so");
    if !gate::compiled(&format!("project_library_parts::{label}"), &built) {
        return None;
    }
    assert!(built.status.success(), "{}", said(&built));
    // SAFETY: the library was just built from the sources of this test, and `run` is its
    // export of the type `i64 -> i64`.
    unsafe {
        let lib = Library::new(dir.join("p.so")).expect("load the library");
        let run = lib
            .get::<unsafe extern "C" fn(i64) -> i64>(b"run")
            .expect("run");
        Some(run(x))
    }
}

const OWN_REGEX: &str = "pub fn rx_kind_match() -> i64 {\n    return 7;\n}\n";

#[test]
fn a_std_module_of_the_project_is_in_the_shared_library() {
    let main = "import std.regex;\nimport lib_a;\n\npub fn run(x: i64) -> i64 {\n    \
                return regex.rx_kind_match() * 10 + lib_a.k() + x;\n}\n\n\
                fn main() -> i64 {\n    return run(0);\n}\n";
    let other = "import std.regex;\n\npub fn k() -> i64 {\n    return rx_kind_match();\n}\n";
    let dir = case(
        "own_regex",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/lib_a.mind", other),
            ("app/src/std/regex.mind", OWN_REGEX),
        ],
    );
    if let Some(code) = exit_of(&dir, "own_regex") {
        assert_eq!(code, 77);
    }
    if let Some(value) = library_gives(&dir, "own_regex_library", 1) {
        assert_eq!(value, 78);
    }
}

const PUSHES: &str = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    \
                      let mut v = vec_new();\n    v.push(1);\n    v.push(2);\n    \
                      return v.len() + x;\n}\n\nfn main() -> i64 {\n    return run(5);\n}\n";

#[test]
fn a_copy_of_std_vec_that_differs_in_a_comment_changes_nothing() {
    let copy = format!("// a local copy\n{VEC}");
    let dir = case(
        "vec_copy",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", PUSHES),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_copy") {
        assert_eq!(code, 7);
    }
    if let Some(value) = library_gives(&dir, "vec_copy_library", 5) {
        assert_eq!(value, 7);
    }
}

#[test]
fn a_changed_std_vec_takes_the_place_only_without_growth_in_place() {
    let copy = format!("{VEC}\npub fn vec_seven() -> i64 {{\n    return 7;\n}}\n");
    let main = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    let mut v = vec_new();\n    \
                v = vec_push(v, 2);\n    return vec_get(v, 0) + vec_seven() + x;\n}\n\n\
                fn main() -> i64 {\n    return run(0);\n}\n";
    let dir = case(
        "vec_more",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_more") {
        assert_eq!(code, 9);
    }

    // 0.10.6 does not build this program: E2003 on `vec_seven`.
    let grows = main.replace("v = vec_push(v, 2);", "v.push(2);");
    let dir = case(
        "vec_more_grows",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", &grows),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    let built = build(&dir, "binary", "p.bin");
    assert!(!built.status.success(), "{}", said(&built));
    assert!(
        said(&built).contains("scope.std_growth_in_place"),
        "{}",
        said(&built)
    );
    assert!(!dir.join("p.bin").exists());
}

#[test]
fn growth_in_place_keeps_the_bundled_module_when_the_program_builds_with_it() {
    // 0.10.6 gives 1.
    let copy = VEC.replacen("    v.len\n}", "    v.len + 100\n}", 1);
    assert_ne!(copy, VEC);
    let main = "import std.vec;\n\npub fn run(x: i64) -> i64 {\n    let mut v = vec_new();\n    \
                v.push(2);\n    return vec_len(v) + x;\n}\n\nfn main() -> i64 {\n    \
                return run(0);\n}\n";
    let dir = case(
        "vec_len_grows",
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/std/vec.mind", &copy),
        ],
    );
    if let Some(code) = exit_of(&dir, "vec_len_grows") {
        assert_eq!(code, 1);
    }
}

#[test]
fn a_c_file_that_is_left_out_of_a_shared_library_is_named() {
    // 0.10.6 builds this library; `run(5)` is 10.
    let manifest = format!(
        "{APP}\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"w.c\", \"host.c\"]\n"
    );
    let main = "pub fn run(x: i64) -> i64 {\n    return x * 2;\n}\n\n\
                fn main() -> i64 {\n    return run(1);\n}\n";
    let dir = case(
        "c_left_out",
        &[
            ("app/Mind.toml", &manifest),
            ("app/src/main.mind", main),
            (
                "app/w.c",
                "long run(long);\nlong wrap(long x) { return run(x) + 1; }\n",
            ),
            (
                "app/host.c",
                "#include \"host_config.h\"\nint main(void) { return HOST_ARG; }\n",
            ),
        ],
    );
    if let Some(value) = library_gives(&dir, "c_left_out", 5) {
        assert_eq!(value, 10);
        let text = said(&build(&dir, "cdylib", "p.so"));
        assert!(
            text.contains("note[build]") && text.contains("w.c, host.c"),
            "{text}"
        );
    }
}

/// The files of a program whose second file has the export list `{ <name>, m }`.
fn given_on(label: &str, name: &str) -> PathBuf {
    let mid = format!(
        "export {{ {name}, m }}\n\nimport low;\n\n\
         fn m(x: i64) -> i64 {{\n    return low.g(x);\n}}\n"
    );
    let main = "import mid;\n\npub fn run(x: i64) -> i64 {\n    return mid.m(x) + 1;\n}\n\n\
                fn main() -> i64 {\n    return run(3);\n}\n";
    let low = "pub fn g(x: i64) -> i64 {\n    return x * 2;\n}\n";
    case(
        label,
        &[
            ("app/Mind.toml", APP),
            ("app/src/main.mind", main),
            ("app/src/mid.mind", &mid),
            ("app/src/low.mind", low),
        ],
    )
}

#[test]
fn a_second_file_gives_on_a_function_of_an_import() {
    let dir = given_on("given_on", "g");
    if let Some(code) = exit_of(&dir, "given_on") {
        assert_eq!(code, 7);
    }
    if let Some(value) = library_gives(&dir, "given_on_library", 3) {
        assert_eq!(value, 7);
    }
}

/// Only the wrappers of the C interface ask for each name of the list.
#[cfg(feature = "ffi-c-user")]
#[test]
fn a_name_that_nobody_has_gets_no_wrapper_in_a_second_file() {
    let dir = given_on("given_on_nothing", "nothing");
    for (emit, file) in [("binary", "p.bin"), ("cdylib", "p.so")] {
        let built = build(&dir, emit, file);
        if gate::is_capability_gap(&said(&built)) {
            return gate::skipped("project_library_parts::given_on_nothing", "no MLIR tools");
        }
        let text = said(&built);
        let refusal = "export `nothing` does not name a lowered function";
        assert!(
            !built.status.success() && text.contains(refusal),
            "{emit}: {text}"
        );
    }
}
