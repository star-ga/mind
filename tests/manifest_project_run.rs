// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What `Mind.toml`, the options and the output path of a project build mean.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test manifest_project_run`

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

const APP: &str = "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n\
                   [build]\nentry = \"src/main.mind\"\n";
const LIB: &str = "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n\n\
                   [build]\nentry = \"src/main.mind\"\n";
const NOTHING: &str = "fn main() -> i64 {\n    0\n}\n";
const CLAMP: &str =
    "pub fn clamp(x: i64) -> i64 {\n    if x > 10 {\n        return 10;\n    }\n    return x;\n}\n";
const CLAMPED: &str = "import helper;\npub fn main() -> i64 {\n    print(clamp(50));\n    0\n}\n";

fn prints(value: i64) -> String {
    format!("pub fn main() -> i64 {{\n    print({value});\n    0\n}}\n")
}

/// The files of one case in a folder of its own.
fn case(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("manifest_project").join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    for (path, text) in files {
        let path = dir.join(path);
        std::fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        std::fs::write(path, text).expect("write");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(require_mindc())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn log(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// What the program at `exe` prints.
fn printed(exe: &Path) -> String {
    let out = Command::new(exe).output().expect("run the executable");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn a_build_to_another_path_leaves_the_project_program() {
    let dir = case(
        "out_elsewhere",
        &[
            ("Mind.toml", APP),
            ("src/main.mind", &prints(42)),
            ("tools/tool.mind", &prints(7)),
        ],
    );
    let first = mindc(&dir, &["build", "--backend", "mlir"]);
    if !gate::compiled("manifest_project::out", &first) {
        return;
    }
    let app = dir.join("target/debug/app");
    let tool = dir.join("tool.bin");
    let out = format!("--out={}", tool.display());
    for emit in ["binary", "object"] {
        let out = mindc(
            &dir,
            &[
                "build",
                "--backend",
                "mlir",
                "--emit",
                emit,
                "tools/tool.mind",
                &out,
                "--no-cache",
            ],
        );
        assert!(out.status.success(), "{emit}:\n{}", log(&out));
        assert_eq!(printed(&app), "42", "{emit}: the project program");
        if emit == "binary" {
            assert_eq!(printed(&tool), "7");
        }
    }
}

#[test]
fn a_shared_library_links_the_declared_c_sources() {
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
                    [build]\nentry = \"src/main.mind\"\nemit = \"cdylib\"\n\n\
                    [targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"shim.c\"]\n\n\
                    [exports]\nc_abi = [\"run\"]\n";
    let dir = case(
        "c_sources",
        &[
            ("Mind.toml", manifest),
            ("shim.c", "long shim_add(long x) { return x + 5; }\n"),
            (
                "src/main.mind",
                "extern \"C\" {\n    fn shim_add(x: i64) -> i64;\n}\n\
                 pub fn run(x: i64) -> i64 {\n    return shim_add(x);\n}\n",
            ),
        ],
    );
    let lib = dir.join("p.so");
    let out = format!("--out={}", lib.display());
    let built = mindc(&dir, &["build", "--backend", "mlir", &out, "--no-cache"]);
    if !gate::compiled("manifest_project::c_sources", &built) {
        return;
    }
    assert_eq!(call(&lib, b"run\0", 37), 42);
}

/// `name(x)` of the shared library at `lib`.
fn call(lib: &Path, name: &[u8], x: i64) -> i64 {
    // SAFETY: the library was built from the source of this test, with this signature.
    unsafe {
        let lib = libloading::Library::new(lib).expect("load the library");
        let run: libloading::Symbol<unsafe extern "C" fn(i64) -> i64> =
            lib.get(name).expect("the export");
        run(x)
    }
}

#[test]
fn a_shared_library_builds_with_the_modules_of_a_path_dependency() {
    let manifest = format!(
        "{APP}emit = \"cdylib\"\n\n[dependencies]\nhelper = {{ path = \"../lib\" }}\n\n\
         [exports]\nc_abi = [\"run\"]\n"
    );
    let dir = case(
        "dep_cdylib",
        &[
            ("app/Mind.toml", &manifest),
            (
                "app/src/main.mind",
                "import codec.wire;\npub fn run(x: i64) -> i64 {\n    return wire.encode(x);\n}\n",
            ),
            ("lib/Mind.toml", LIB),
            (
                "lib/src/codec/wire.mind",
                "pub fn encode(x: i64) -> i64 {\n    return x + 1;\n}\n",
            ),
            ("lib/src/main.mind", NOTHING),
        ],
    );
    let app = dir.join("app");
    let locked = mindc(&app, &["lock"]);
    assert!(locked.status.success(), "{}", log(&locked));
    let lib = dir.join("p.so");
    let out = format!("--out={}", lib.display());
    let built = mindc(&app, &["build", "--backend", "mlir", &out, "--no-cache"]);
    if !gate::compiled("manifest_project::dep_cdylib", &built) {
        return;
    }
    assert_eq!(call(&lib, b"run\0", 41), 42);
}

/// `lib` and an `app` beside it that declares it with `spec`.
fn with_lib(name: &str, spec: &str) -> PathBuf {
    let manifest = format!("{APP}\n[dependencies]\nhelper = {{ {spec} }}\n");
    case(
        name,
        &[
            ("app/Mind.toml", &manifest),
            ("app/src/main.mind", CLAMPED),
            ("lib/Mind.toml", LIB),
            ("lib/src/helper.mind", CLAMP),
            ("lib/src/main.mind", NOTHING),
        ],
    )
    .join("app")
}

/// `mindc lock`, then the MLIR build to `p.bin`: what it prints.
fn lock_and_print(dir: &Path, label: &str) -> Option<String> {
    let locked = mindc(dir, &["lock"]);
    assert!(locked.status.success(), "{label}: {}", log(&locked));
    let exe = dir.join("p.bin");
    let out = format!("--out={}", exe.display());
    let built = mindc(dir, &["build", "--backend", "mlir", &out, "--no-cache"]);
    gate::compiled(&format!("manifest_project::{label}"), &built).then(|| printed(&exe))
}

#[test]
fn a_dependency_with_a_path_is_built_from_the_path() {
    let spec = "git = \"file:///nonexistent/helper\", rev = \"abc1234\", path = \"../lib\"";
    if let Some(text) = lock_and_print(&with_lib("path_wins", spec), "path_wins") {
        assert_eq!(text, "10");
    }
}

#[test]
fn an_unknown_key_of_a_dependency_is_named_and_the_build_goes_on() {
    let dir = with_lib("unknown_key", "path = \"../lib\", versoin = \"2.0\"");
    let text = log(&mindc(&dir, &["lock"]));
    for part in ["warning[manifest]", "unknown key `versoin`", "version"] {
        assert!(text.contains(part), "{part}: {text}");
    }
    if let Some(printed) = lock_and_print(&dir, "unknown_key") {
        assert_eq!(printed, "10");
    }
    // A key that is read is not named.
    let spec = "path = \"../lib\", version = \"0.1.0\", features = []";
    let dir = with_lib("known_keys", spec);
    let text = log(&mindc(&dir, &["lock"]));
    assert!(!text.contains("unknown key"), "{text}");
    if let Some(printed) = lock_and_print(&dir, "known_keys") {
        assert_eq!(printed, "10");
    }
}

#[test]
fn a_target_triple_under_its_other_name_is_named_and_ignored() {
    // A system that no test host is: the key is not read, so the host program is built.
    let manifest =
        format!("{APP}\n[targets.cpu]\nbackend = \"cpu\"\ntriple = \"aarch64-apple-darwin\"\n");
    let dir = case(
        "triple",
        &[("Mind.toml", &manifest), ("src/main.mind", &prints(7))],
    );
    let out = mindc(&dir, &["build", "--backend", "mlir", "--no-cache"]);
    let text = log(&out);
    assert!(
        text.contains("`triple` in [targets.cpu] is ignored"),
        "{text}"
    );
    if gate::compiled("manifest_project::triple", &out) {
        assert!(out.status.success(), "{text}");
        assert_eq!(printed(&dir.join("target/debug/app")), "7");
    }
}

#[test]
fn an_example_inside_its_library_stays_locked() {
    let manifest = format!("{APP}\n[dependencies]\nhelper = {{ path = \"../..\" }}\n");
    let dir = case(
        "example_inside",
        &[
            ("lib/Mind.toml", LIB),
            ("lib/src/helper.mind", CLAMP),
            ("lib/src/main.mind", NOTHING),
            ("lib/examples/demo/Mind.toml", &manifest),
            ("lib/examples/demo/src/main.mind", CLAMPED),
        ],
    )
    .join("lib/examples/demo");
    let Some(text) = lock_and_print(&dir, "example_inside") else {
        return;
    };
    assert_eq!(text, "10");
    // The lock file, the build output and an edit of the example do not move the hash.
    std::fs::write(dir.join("src/main.mind"), prints(3)).expect("write");
    let again = mindc(&dir, &["build", "--backend", "mlir", "--no-cache"]);
    assert!(again.status.success(), "{}", log(&again));
    // A change of the dependency does.
    let changed = CLAMP.replace("10", "11");
    std::fs::write(dir.join("../../src/helper.mind"), changed).expect("write");
    let stale = mindc(&dir, &["build", "--backend", "mlir", "--no-cache"]);
    assert!(!stale.status.success(), "{}", log(&stale));
    assert!(log(&stale).contains("drifted"), "{}", log(&stale));
}

#[test]
fn a_filter_of_the_test_table_hides_no_failure() {
    let manifest = format!("{APP}\n[test]\nfilter = \"fast\"\n");
    let tests = "pub fn main() -> i64 {\n    0\n}\n#[test]\nfn t_fast() {\n    assert 1 == 1\n}\n\
                 #[test]\nfn t_slow() {\n    assert 1 == 2\n}\n";
    let dir = case(
        "test_table",
        &[("Mind.toml", &manifest), ("src/main.mind", tests)],
    );
    let out = mindc(&dir, &["test", "."]);
    let text = log(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("t_fast") && text.contains("t_slow"), "{text}");
    assert!(text.contains("`fast` of [test]"), "{text}");
    // The command line filters.
    let out = mindc(&dir, &["test", ".", "--filter", "slow"]);
    let text = log(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("t_slow"), "{text}");
}
