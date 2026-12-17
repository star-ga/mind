// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `[dependencies] helper = { path = "../lib" }` supplies modules to a build.
//!
//! The source root of each path dependency joins the import closure of the
//! root package. Every guard of that join has its own case:
//!
//! 1. the two-package fixture builds and its program exits 42;
//! 2. a missing path is a diagnostic that names the dependency;
//! 3. a dependency folder that others can write is refused (the owner rule of
//!    a project boundary), a 0755 one builds;
//! 4. the cache key covers the dependency sources and its `Mind.toml`, in the
//!    build path and in the public in-process key alike;
//! 5. a module name in both source roots is refused, so is a file name that
//!    two members of the build share, so is a dependency folder that lies
//!    inside the root source tree;
//! 6. the same sources at two paths build to one binary.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

const TARGET: &str = "path_dependency_build";

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(name: &str, backend: &str, deps: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
    )
}

const LIB_HELPER: &str = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";
const LIB_MAIN: &str = "fn main() -> i64 {\n    0\n}\n";
const APP_MAIN: &str = "import helper;\n\nfn main() -> i64 {\n    helper.add_one(41)\n}\n";

/// `<base>/lib` (package `helper`) and `<base>/app` (path dependency on it).
fn two_packages(base: &Path, backend: &str) -> PathBuf {
    write(base, "lib/Mind.toml", &manifest("helper", backend, ""));
    write(base, "lib/src/main.mind", LIB_MAIN);
    write(base, "lib/src/helper.mind", LIB_HELPER);
    let deps = "[dependencies]\nhelper = { path = \"../lib\" }\n\n";
    write(base, "app/Mind.toml", &manifest("app", backend, deps));
    write(base, "app/src/main.mind", APP_MAIN);
    base.join("app")
}

/// A build checks `Mind.lock` (cases in `path_dependency_lock.rs`), so each build
/// here follows `mindc lock`. A lock that cannot be made is left to the build.
fn mindc(cwd: &Path, args: &[&str]) -> Output {
    if args.first() == Some(&"build") {
        run(cwd, &["lock"]);
    }
    run(cwd, args)
}

fn run(cwd: &Path, args: &[&str]) -> Output {
    let home = cwd.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(cwd)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn mlir_tools_present() -> bool {
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = ["mlir-opt", "mlir-translate", "clang"]
        .iter()
        .all(|t| on_path(t));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}

/// Build `app` into `out`, run the program, and give (build output, exit code).
fn build_and_run(app: &Path, flags: &[&str]) -> (Output, Option<i32>) {
    let mut args = vec!["build", "-v", "--out", "t"];
    args.extend_from_slice(flags);
    let out = mindc(app, &args);
    if !out.status.success() {
        return (out, None);
    }
    let code = Command::new(app.join("t")).status().unwrap().code();
    (out, code)
}

// ---------------------------------------------------------------------------
// 1. The fixture builds and runs
// ---------------------------------------------------------------------------

#[test]
fn a_path_dependency_module_joins_the_build_and_the_program_exits_42() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    let (out, code) = build_and_run(&app, &["--no-cache"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("Sources: 2 files"),
        "stdout: {}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert_eq!(code, Some(42));
}

#[test]
fn a_path_dependency_module_joins_the_native_build_and_the_program_exits_42() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "native");
    // The native lane has no module-qualified call (`helper.add_one(..)` is
    // refused for a module of the root package too): it calls by bare name.
    write(
        &app,
        "src/main.mind",
        "import helper;\n\nfn main() -> i64 {\n    add_one(41)\n}\n",
    );
    let (out, code) = build_and_run(&app, &["--no-cache"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(code, Some(42));
}

// ---------------------------------------------------------------------------
// 2. A missing path is a diagnostic
// ---------------------------------------------------------------------------

#[test]
fn a_missing_dependency_path_is_a_diagnostic_that_names_the_dependency() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    fs::remove_dir_all(td.path().join("lib")).unwrap();
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("path dependency `helper`"), "{err}");
    assert!(err.contains("the path cannot be resolved"), "{err}");
    assert!(err.contains("../lib"), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!app.join("t").exists());
}

#[test]
fn a_dependency_folder_without_a_manifest_is_refused() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    fs::remove_file(td.path().join("lib/Mind.toml")).unwrap();
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("path dependency `helper`"), "{err}");
}

// ---------------------------------------------------------------------------
// 3. The owner rule of a project boundary applies to the dependency folder
// ---------------------------------------------------------------------------

#[test]
fn a_dependency_folder_others_can_write_is_refused_and_a_0755_one_builds() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    let lib = td.path().join("lib");
    fs::set_permissions(&lib, fs::Permissions::from_mode(0o777)).unwrap();
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("path dependency `helper`"), "{err}");
    assert!(err.contains("writable by others"), "{err}");
    assert!(!app.join("t").exists());

    fs::set_permissions(&lib, fs::Permissions::from_mode(0o755)).unwrap();
    let (out, code) = build_and_run(&app, &["--no-cache"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(code, Some(42));
}

// ---------------------------------------------------------------------------
// 4. The cache key covers the dependency
// ---------------------------------------------------------------------------

#[test]
fn the_cache_key_covers_the_dependency_sources_and_its_manifest() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    let (out, code) = build_and_run(&app, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(code, Some(42));

    // Positive control: the second build of unchanged inputs is a cache hit.
    let (out, code) = build_and_run(&app, &[]);
    assert!(stderr(&out).contains("[CACHE HIT]"), "{}", stderr(&out));
    assert_eq!(code, Some(42));

    // A dependency source edit is not served from the cache.
    let lib = td.path().join("lib");
    write(
        &lib,
        "src/helper.mind",
        &LIB_HELPER.replace("x + 1", "x + 2"),
    );
    let (out, code) = build_and_run(&app, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!stderr(&out).contains("[CACHE HIT]"), "{}", stderr(&out));
    assert_eq!(code, Some(43));

    // So is an edit of the dependency manifest, which places its source root.
    let (_, _) = build_and_run(&app, &[]);
    let text = fs::read_to_string(lib.join("Mind.toml")).unwrap();
    write(&lib, "Mind.toml", &text.replace("0.1.0", "0.2.0"));
    let (out, code) = build_and_run(&app, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(!stderr(&out).contains("[CACHE HIT]"), "{}", stderr(&out));
    assert_eq!(code, Some(43));
}

// ---------------------------------------------------------------------------
// 5. Name collisions are refused
// ---------------------------------------------------------------------------

#[test]
fn a_module_name_in_both_roots_is_refused() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    write(
        &app,
        "src/helper.mind",
        "pub fn add_one(x: i64) -> i64 {\n    x\n}\n",
    );
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("module `crate.helper`"), "{err}");
    assert!(err.contains("one source root only"), "{err}");
    assert!(err.contains("lib/src/helper.mind"), "{err}");
    assert!(err.contains("app/src/helper.mind"), "{err}");
    assert!(!app.join("t").exists());
}

#[test]
fn a_module_name_in_two_dependencies_is_refused() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    write(td.path(), "lib2/Mind.toml", &manifest("other", "mlir", ""));
    write(td.path(), "lib2/src/main.mind", LIB_MAIN);
    write(td.path(), "lib2/src/helper.mind", LIB_HELPER);
    let deps = "[dependencies]\nhelper = { path = \"../lib\" }\nother = { path = \"../lib2\" }\n\n";
    write(&app, "Mind.toml", &manifest("app", "mlir", deps));
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("path dependency `other`"), "{err}");
    assert!(err.contains("one source root only"), "{err}");
}

#[test]
fn a_file_name_that_two_members_share_is_refused() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    // `a.shared` and `shared` are two module names with one file stem; both
    // objects would be `shared.o`.
    write(
        &app,
        "src/a/shared.mind",
        "pub fn one() -> i64 {\n    1\n}\n",
    );
    write(
        td.path(),
        "lib/src/shared.mind",
        "pub fn two() -> i64 {\n    2\n}\n",
    );
    write(
        &app,
        "src/main.mind",
        "import helper;\nimport shared;\nimport a.shared;\n\nfn main() -> i64 {\n    helper.add_one(41)\n}\n",
    );
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("share the file name `shared`"), "{err}");
    assert!(err.contains("`helper` may not reuse"), "{err}");
}

#[test]
fn a_dependency_folder_inside_the_root_source_tree_is_refused() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    fs::rename(td.path().join("lib"), app.join("src/vendor")).unwrap();
    fs::rename(
        app.join("src/vendor/src/helper.mind"),
        app.join("src/vendor/helper.mind"),
    )
    .unwrap();
    write(
        &app.join("src/vendor"),
        "Mind.toml",
        &manifest("helper", "mlir", "").replace("src/main.mind", "main.mind"),
    );
    fs::rename(
        app.join("src/vendor/src/main.mind"),
        app.join("src/vendor/main.mind"),
    )
    .unwrap();
    let deps = "[dependencies]\nhelper = { path = \"src/vendor\" }\n\n";
    write(&app, "Mind.toml", &manifest("app", "mlir", deps));
    let out = mindc(&app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("one source root only"), "{err}");
}

// ---------------------------------------------------------------------------
// 6. One binary for one source, wherever it lies
// ---------------------------------------------------------------------------

#[test]
fn the_same_sources_at_two_paths_build_to_one_binary() {
    if !mlir_tools_present() {
        return;
    }
    let (a, b) = (TempDir::new().unwrap(), TempDir::new().unwrap());
    let nested = b.path().join("deeper/still");
    fs::create_dir_all(&nested).unwrap();
    let mut bytes = Vec::new();
    for base in [a.path(), nested.as_path()] {
        let app = two_packages(base, "mlir");
        let (out, code) = build_and_run(&app, &["--no-cache"]);
        assert!(out.status.success(), "{}", stderr(&out));
        assert_eq!(code, Some(42));
        bytes.push(fs::read(app.join("t")).unwrap());
    }
    assert!(
        bytes[0] == bytes[1],
        "binary differs by the path of the sources"
    );
}

/// The public in-process key (`compile_cache_key`) is a second construction
/// site of the key: it must see the dependency `Mind.toml` too.
#[test]
fn the_public_cache_key_covers_the_dependency_manifest() {
    use libmind::build::{CacheKeyFlags, compile_cache_key};
    use libmind::project::{BuildTarget, EmitKind, OptimizeLevel};
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    let lib = td.path().join("lib");
    let sources = vec![app.join("src/main.mind"), lib.join("src/helper.mind")];
    let flags = CacheKeyFlags {
        target: BuildTarget::Cpu,
        optimize: OptimizeLevel::Debug,
        emit: EmitKind::Binary,
        edition: 2024,
    };
    let exe = Path::new(env!("CARGO_BIN_EXE_mindc"));
    let key = || compile_cache_key(APP_MAIN.as_bytes(), flags, exe, &app, &sources);
    let before = key();
    assert!(before.is_some(), "the key must exist for a probed mindc");
    assert_eq!(before, key(), "unchanged inputs must give one key");
    let text = fs::read_to_string(lib.join("Mind.toml")).unwrap();
    write(&lib, "Mind.toml", &text.replace("0.1.0", "0.2.0"));
    assert_ne!(
        before,
        key(),
        "a dependency manifest edit must change the key"
    );
}
