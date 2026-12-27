// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Mind.lock` names the folder that a build reads.
//!
//! The build reads the dependency folder that `Mind.toml` names and hashes the
//! folder that `Mind.lock` names. The two must be the same string, or a build
//! compiles a folder that was never locked. Each case runs on both routes
//! (MLIR when its tools are installed):
//!
//! 1. a path changed in `Mind.toml` after the lock: `mindc lock --check` and
//!    the build both refuse; `mindc lock` again: the build uses the new folder;
//! 2. a git URL changed in `Mind.toml` after the lock: refused as stale, before
//!    the cache is read; the same URL as the lock reaches the cache check;
//! 3. a cached build does not skip the lock check.
//!
//! 4. a name that a file of the package takes from a file that nothing imports does not go to a
//!    dependency that declares it too: the build stops and names it.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

const TARGET: &str = "path_dependency_retarget";

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const LIB_MAIN: &str = "fn main() -> i64 {\n    0\n}\n";
const HELPER: &str = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";
const REV: &str = "0123456789abcdef0123456789abcdef01234567";

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(backend: &str, deps: &str) -> String {
    format!(
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
    )
}

/// `<base>/lib1` adds 1, `<base>/lib2` adds 7; both are package `helper`.
/// `<base>/app` reads `helper` from `lib1`, and `main` calls `add_one(41)`.
fn packages(base: &Path, backend: &str) -> PathBuf {
    for (dir, body) in [
        ("lib1", HELPER),
        ("lib2", &HELPER.replace("x + 1", "x + 7")),
    ] {
        let toml = "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
        write(
            base,
            &format!("{dir}/Mind.toml"),
            &format!("{toml}backend = \"{backend}\"\n"),
        );
        write(base, &format!("{dir}/src/main.mind"), LIB_MAIN);
        write(base, &format!("{dir}/src/helper.mind"), body);
    }
    let call = if backend == "mlir" {
        "helper.add_one"
    } else {
        "add_one"
    };
    let main = format!("import helper;\n\nfn main() -> i64 {{\n    {call}(41)\n}}\n");
    write(base, "app/src/main.mind", &main);
    let app = base.join("app");
    point(&app, backend, "../lib1", "");
    app
}

/// `helper` at `path`, plus `extra` lines in `[dependencies]`.
fn point(app: &Path, backend: &str, path: &str, extra: &str) {
    let deps = format!("[dependencies]\nhelper = {{ path = \"{path}\" }}\n{extra}\n");
    write(app, "Mind.toml", &manifest(backend, &deps));
}

fn mindc(cwd: &Path, args: &[&str]) -> Output {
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

fn lock(app: &Path) {
    let out = mindc(app, &["lock"]);
    assert!(out.status.success(), "mindc lock: {}", stderr(&out));
}

/// `mindc build` into `out`, with the build cache on or off.
fn build(app: &Path, out: &str, cache: bool) -> (Output, Option<i32>) {
    let mut args = vec!["build"];
    if !cache {
        args.push("--no-cache");
    }
    args.extend(["--out", out]);
    let built = mindc(app, &args);
    let code = built
        .status
        .success()
        .then(|| Command::new(app.join(out)).status().unwrap().code())
        .flatten();
    (built, code)
}

/// A build that exits 0 and whose program exits with `want`.
fn builds(app: &Path, out: &str, cache: bool, want: i32, backend: &str) {
    let (built, code) = build(app, out, cache);
    assert!(built.status.success(), "{backend}: {}", stderr(&built));
    assert_eq!(code, Some(want), "{backend}");
}

/// A refused build: exit 1 (MLIR route) or 3 (native route), no artifact.
fn refused(app: &Path, out: &str, cache: bool) -> String {
    let _ = fs::remove_file(app.join(out));
    let (built, _) = build(app, out, cache);
    let err = stderr(&built);
    assert!(matches!(built.status.code(), Some(1 | 3)), "{err}");
    assert!(!err.contains("panicked"), "{err}");
    assert!(!app.join(out).exists(), "an artifact was written: {err}");
    err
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

/// The routes this host can run: native always, MLIR when its tools exist.
fn backends() -> Vec<&'static str> {
    let mut found = vec!["native"];
    if mlir_tools_present() {
        found.push("mlir");
    }
    found
}

const RETARGET: &str =
    "Mind.lock entry for 'helper' has source 'path:../lib1' but Mind.toml names 'path:../lib2'";

/// The path of `helper` goes from `lib1` to `lib2` with `Mind.lock` unchanged:
/// the lock check and the build must both refuse.
fn assert_retarget_refused(app: &Path, backend: &str, cache: bool) {
    point(app, backend, "../lib2", "");
    let check = mindc(app, &["lock", "--check"]);
    assert_eq!(
        check.status.code(),
        Some(1),
        "{backend}: {}",
        stderr(&check)
    );
    let err = refused(app, "t2", cache);
    assert!(err.contains(RETARGET), "{backend}: {err}");
}

#[test]
fn a_dependency_path_changed_after_the_lock_is_refused_until_it_is_locked_again() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = packages(td.path(), backend);
        lock(&app);
        builds(&app, "t", false, 42, backend);
        assert_retarget_refused(&app, backend, false);
        lock(&app);
        builds(&app, "t3", false, 48, backend);
    }
}

#[test]
fn a_git_url_changed_after_the_lock_is_refused_as_stale() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = packages(td.path(), backend);
        lock(&app);
        // `mindc lock` writes this form for a git dependency; the test adds the
        // entry by text so that no network call is made.
        let entry = format!(
            "\n[[dependencies]]\nname = \"g\"\nsource = \"git+https://example.invalid/a/b\"\nrev = \"{REV}\"\ntree_sha256 = \"{}\"\nsource_resolved = \"\"\n",
            "ab".repeat(32)
        );
        let lock_text = fs::read_to_string(app.join("Mind.lock")).unwrap();
        write(&app, "Mind.lock", &format!("{lock_text}{entry}"));
        let git = |url: &str| format!("g = {{ git = \"{url}\", rev = \"{REV}\" }}\n");
        // Control: the URL of the lock passes the compare and reaches the cache.
        point(
            &app,
            backend,
            "../lib1",
            &git("https://example.invalid/a/b"),
        );
        let err = refused(&app, "t", false);
        assert!(err.contains("not in cache"), "{backend}: {err}");
        // The URL changed: refused as stale, before the cache is read.
        point(
            &app,
            backend,
            "../lib1",
            &git("https://example.invalid/a/c"),
        );
        let err = refused(&app, "t", false);
        let want = "Mind.lock entry for 'g' has source 'git+https://example.invalid/a/b' but Mind.toml names 'git+https://example.invalid/a/c'";
        assert!(err.contains(want), "{backend}: {err}");
        assert!(!err.contains("not in cache"), "{backend}: {err}");
    }
}

#[test]
fn a_cache_hit_does_not_skip_the_lock_check() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = packages(td.path(), backend);
        lock(&app);
        builds(&app, "t", true, 42, backend);
        builds(&app, "t", true, 42, backend);
        let lock_text = fs::read_to_string(app.join("Mind.lock")).unwrap();
        fs::remove_file(app.join("Mind.lock")).unwrap();
        let err = refused(&app, "t", true);
        assert!(err.contains("Mind.lock not found"), "{backend}: {err}");
        write(&app, "Mind.lock", &lock_text);
        assert_retarget_refused(&app, backend, true);
    }
}

const LIMITS: &str = "pub const MAX_ITEMS: i64 = 7;\n";
const SIZE_1: &str = "pub fn size() -> i64 {\n    return 1;\n}\n";
const SIZE_2: &str = "pub fn size() -> i64 {\n    return 2;\n}\n";
const NOTHING: &str = "pub fn nothing() -> i64 {\n    return 0;\n}\n";

/// `<base>/app` with these files, and the module `helper` of its dependency.
fn app_with(base: &Path, files: &[(&str, &str)], helper: &str) -> PathBuf {
    let app = packages(base, "mlir");
    write(base, "lib1/src/helper.mind", helper);
    for (name, text) in files {
        write(base, &format!("app/src/{name}"), text);
    }
    lock(&app);
    app
}

#[test]
fn a_dependency_does_not_take_the_name_of_a_root_file() {
    if !backends().contains(&"mlir") {
        return;
    }
    let main =
        "import helper;\n\nfn main() -> i64 {\n    return MAX_ITEMS + helper.nothing();\n}\n";
    let helper = format!("{NOTHING}\npub const MAX_ITEMS: i64 = 99;\n");
    let files = [("main.mind", main), ("limits.mind", LIMITS)];
    let td = TempDir::new().unwrap();
    let err = refused(&app_with(td.path(), &files, &helper), "t", false);
    assert!(err.contains("both declare `MAX_ITEMS`"), "{err}");
    // The same with one more name of the file that another root file has too.
    let limits = format!("{LIMITS}\n{SIZE_1}");
    let with_other = format!("import other;\n{main}");
    let files = [
        ("main.mind", with_other.as_str()),
        ("limits.mind", &limits),
        ("other.mind", SIZE_2),
    ];
    let td = TempDir::new().unwrap();
    let err = refused(&app_with(td.path(), &files, &helper), "t", false);
    assert!(err.contains("both declare `MAX_ITEMS`"), "{err}");
    // Control: the constant has one owner.
    let files = [("main.mind", main), ("limits.mind", LIMITS)];
    let one_owner = helper.replace("MAX_ITEMS", "MAX_OTHER");
    let td = TempDir::new().unwrap();
    builds(
        &app_with(td.path(), &files, &one_owner),
        "t",
        false,
        7,
        "mlir",
    );
}

/// A root file that no root file uses changes nothing, also with a name of the dependency, and
/// also when the program names the function of the dependency by its module or by an import.
#[test]
fn an_unused_root_file_with_a_name_of_a_dependency_is_no_part_of_the_build() {
    if !backends().contains(&"mlir") {
        return;
    }
    let main = "import helper;\n\nfn main() -> i64 {\n    return helper.nothing() + 5;\n}\n";
    let helper = format!("{NOTHING}\n{SIZE_2}");
    let owned = "import helper;\n\nfn main() -> i64 {\n    return helper.size() + 5;\n}\n";
    for (main, want) in [(main, 5), (owned, 7)] {
        let files = [("main.mind", main), ("draft.mind", SIZE_1)];
        let td = TempDir::new().unwrap();
        builds(
            &app_with(td.path(), &files, &helper),
            "t",
            false,
            want,
            "mlir",
        );
    }
}
