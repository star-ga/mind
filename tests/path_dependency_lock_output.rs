// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Mind.lock` and the output of a build in the folder of a path dependency.
//!
//! A build of a package writes `.mind-build.lock` and `target/` at its root.
//! The lock of a project that depends on that package leaves both out, and
//! no source leaves the lock with them:
//!
//! 1. a build in the dependency leaves the lock of its user true;
//! 2. the hash of a clean folder is the one that older locks hold, and only
//!    the two names, only at the root, are left out;
//! 3. a package with a source below `target/` builds, and a change of that
//!    source changes the lock: by the entry of the manifest, by a link to it,
//!    by a link with the name `target`. A link with such a name, or below
//!    `target/`, that is moved to another source changes the lock too;
//! 4. a project with C sources keeps the whole tree in its lock, because a C
//!    source or a header can be any file;
//! 5. a lock that an older compiler made over build output stays true;
//! 6. the drift error names a file that was added at the root.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::gate;

const TARGET: &str = "path_dependency_lock_output";

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use libmind::deps::compute_tree_sha256;
use tempfile::TempDir;

/// `tree_sha256` of the `lib` folder of [`two_packages`] with the native back
/// end, as the compiler before this rule wrote it (also computed by hand from
/// the algorithm in RFC 0009, 3.3).
const CLEAN_LIB_SHA256: &str = "5f9fb0b917e5e98773333d322ac2e447890124f183e3c9e66dd7cda8508651eb";

const LIB_MAIN: &str = "fn main() -> i64 {\n    0\n}\n";
const HELPER: &str = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(name: &str, backend: &str, entry: &str, rest: &str) -> String {
    format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"{entry}\"\nbackend = \"{backend}\"\n{rest}"
    )
}

const DEPS: &str = "\n[dependencies]\nhelper = { path = \"../lib\" }\n";

/// `<base>/app` that depends on `<base>/lib`, whose entry is `<dir>/main.mind`
/// and whose module `helper` lies beside it.
fn packages_with_entry_in(base: &Path, backend: &str, dir: &str) -> PathBuf {
    let entry = format!("{dir}/main.mind");
    write(
        base,
        "lib/Mind.toml",
        &manifest("helper", backend, &entry, ""),
    );
    write(base, &format!("lib/{entry}"), LIB_MAIN);
    write(base, &format!("lib/{dir}/helper.mind"), HELPER);
    // The native lane calls a module by bare name.
    let call = match backend {
        "mlir" => "helper.add_one",
        _ => "add_one",
    };
    let main = format!("import helper;\n\nfn main() -> i64 {{\n    {call}(41)\n}}\n");
    write(
        base,
        "app/Mind.toml",
        &manifest("app", backend, "src/main.mind", DEPS),
    );
    write(base, "app/src/main.mind", &main);
    base.join("app")
}

fn two_packages(base: &Path, backend: &str) -> PathBuf {
    packages_with_entry_in(base, backend, "src")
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

/// The hash of the one dependency in the lock of `app`.
fn locked_hash(app: &Path) -> String {
    let text = fs::read_to_string(app.join("Mind.lock")).unwrap();
    let line = text.lines().find(|line| line.starts_with("tree_sha256"));
    line.unwrap().split('"').nth(1).unwrap().to_string()
}

fn lock_is_true(app: &Path) -> bool {
    mindc(app, &["lock", "--check"]).status.success()
}

/// Build `app` and run the program: 42 is the value of the sources as written.
fn builds_42(app: &Path, note: &str) {
    builds(app, 42, note);
}

fn builds(app: &Path, value: i32, note: &str) {
    let built = mindc(app, &["build", "--no-cache", "--out", "t"]);
    assert!(built.status.success(), "{note}: {}", stderr(&built));
    let code = Command::new(app.join("t")).status().unwrap().code();
    assert_eq!(code, Some(value), "{note}");
}

/// A refused build: a non-zero exit, the diagnostic, and no artifact.
fn refused(app: &Path, note: &str) -> String {
    let _ = fs::remove_file(app.join("t"));
    let built = mindc(app, &["build", "--no-cache", "--out", "t"]);
    let err = stderr(&built);
    assert!(
        matches!(built.status.code(), Some(1 | 3)),
        "{note}: the build was not refused: {err}"
    );
    assert!(!err.contains("panicked"), "{note}: {err}");
    assert!(!app.join("t").exists(), "{note}: an artifact was written");
    err
}

/// The routes this host can run: native always, MLIR when its tools exist.
fn backends() -> Vec<&'static str> {
    let on_path = |tool: &&str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    if ["mlir-opt", "mlir-translate", "clang"].iter().all(on_path) {
        return vec!["native", "mlir"];
    }
    gate::skipped(TARGET, "MLIR tools are not installed");
    vec!["native"]
}

#[test]
fn a_build_in_the_dependency_leaves_the_lock_true() {
    for backend in backends() {
        for release in [false, true] {
            let note = format!("{backend}, release {release}");
            let td = TempDir::new().unwrap();
            let app = two_packages(td.path(), backend);
            lock(&app);
            let lib = td.path().join("lib");
            let out = td.path().join("elsewhere");
            let mut args = vec!["build", "--out", out.to_str().unwrap()];
            if release {
                args.push("--release");
            }
            let built = mindc(&lib, &args);
            assert!(built.status.success(), "{note}: {}", stderr(&built));
            // `mindc build` with no `--out` puts its output below `target/`.
            let default = mindc(&lib, &["build"]);
            assert!(default.status.success(), "{note}: {}", stderr(&default));
            // The builds did write into the folder, else this case shows
            // nothing. The native route takes no project lock.
            let marker = lib.join(".mind-build.lock");
            assert_eq!(marker.exists(), backend == "mlir", "{note}");
            assert!(lib.join("target").is_dir(), "{note}");
            assert!(lock_is_true(&app), "{note}: the lock is stale");
            builds_42(&app, &note);
        }
    }
}

#[test]
fn a_clean_folder_keeps_its_hash_and_only_the_root_names_are_left_out() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "native");
    let lib = td.path().join("lib");
    let locked_with = |hash: &str| {
        lock(&app);
        locked_hash(&app) == hash
    };
    assert_eq!(compute_tree_sha256(&lib).unwrap(), CLEAN_LIB_SHA256);
    assert!(locked_with(CLEAN_LIB_SHA256), "a clean folder");
    write(&lib, ".mind-build.lock", "");
    write(&lib, "target/release/helper", "output");
    assert!(locked_with(CLEAN_LIB_SHA256), "with the output of a build");
    // The hash of a git checkout still holds the whole tree.
    assert_ne!(compute_tree_sha256(&lib).unwrap(), CLEAN_LIB_SHA256);
    // Any other name, and the same names below the root, are in the lock.
    for rel in ["src/target/x", "src/.mind-build.lock", "targets/x", "out/x"] {
        write(&lib, rel, "x");
        assert!(!lock_is_true(&app), "{rel} is not in the lock");
        fs::remove_file(lib.join(rel)).unwrap();
        assert!(lock_is_true(&app), "{rel}: the lock is stale without it");
    }
}

/// The module `helper` at a place that a lock can leave out, and its file.
fn plant(base: &Path, backend: &str, case: &str) -> (PathBuf, PathBuf) {
    let lib = base.join("lib");
    let moved = |dir: &str, link: &str, from: &str| {
        let app = packages_with_entry_in(base, backend, from);
        let file = lib.join(dir).join("helper.mind");
        fs::create_dir(lib.join(dir)).unwrap();
        fs::rename(lib.join(from).join("helper.mind"), &file).unwrap();
        let up = if from == "." { "" } else { "../" };
        symlink(format!("{up}{dir}/helper.mind"), lib.join(from).join(link)).unwrap();
        (app, file)
    };
    let below = |dir: &str| {
        let app = packages_with_entry_in(base, backend, dir);
        (app, lib.join(dir).join("helper.mind"))
    };
    match case {
        "entry in a folder of its own" => below("gen"),
        "entry in target" => below("target/gen"),
        "entry in .git" => below(".git"),
        "link to a file in target" => moved("target", "helper.mind", "src"),
        "link to a file in .git" => moved(".git", "helper.mind", "src"),
        "link with the name target" => moved(".git", "target", "."),
        other => panic!("no such case: {other}"),
    }
}

#[test]
fn a_source_below_target_builds_and_its_change_changes_the_lock() {
    for backend in backends() {
        for case in [
            "entry in a folder of its own",
            "entry in target",
            "link to a file in target",
            "link to a file in .git",
            "link with the name target",
        ] {
            let note = format!("{backend}, {case}");
            let td = TempDir::new().unwrap();
            let (app, source) = plant(td.path(), backend, case);
            lock(&app);
            builds_42(&app, &note);
            assert!(lock_is_true(&app), "{note}: the lock is stale");
            let before = locked_hash(&app);

            fs::write(&source, HELPER.replace("x + 1", "x + 2")).unwrap();
            assert!(!lock_is_true(&app), "{note}: the change is not in the lock");
            let err = refused(&app, &note);
            assert!(err.contains("drifted from Mind.lock"), "{note}: {err}");
            lock(&app);
            assert_ne!(locked_hash(&app), before, "{note}");
            builds(&app, 43, &note);
        }
    }
}

/// The sources stay as they are, and a link on the way to them is moved from
/// the first folder to the second one. `#` stands for the number of the folder.
#[test]
fn a_moved_link_on_the_way_to_a_source_changes_the_lock() {
    for backend in backends() {
        for (entry_dir, link, folder, to) in [
            ("src", "src", "gen#", "gen#"), // control: each lock has this name
            ("target", "target", "gen#", "gen#"),
            ("target/gen", "target/gen", "gen#", "../gen#"),
            (".", "target", ".gen#", ".gen#/helper.mind"),
            (".", ".mind-build.lock", ".gen#", ".gen#/helper.mind"),
        ] {
            let note = format!("{backend}, {entry_dir}/main.mind, link {link}");
            let td = TempDir::new().unwrap();
            let lib = td.path().join("lib");
            for (number, value) in [("1", "x + 1"), ("2", "x + 2")] {
                let folder = folder.replace('#', number);
                write(&lib, &format!("{folder}/main.mind"), LIB_MAIN);
                let helper = HELPER.replace("x + 1", value);
                write(&lib, &format!("{folder}/helper.mind"), &helper);
            }
            let link = lib.join(link);
            fs::create_dir_all(link.parent().unwrap()).unwrap();
            symlink(to.replace('#', "1"), &link).unwrap();
            let app = packages_with_entry_in(td.path(), backend, entry_dir);
            if entry_dir == "." {
                // The module comes by the link only.
                fs::remove_file(lib.join("helper.mind")).unwrap();
            }
            lock(&app);
            builds_42(&app, &note);
            assert!(lock_is_true(&app), "{note}: the lock is stale");

            fs::remove_file(&link).unwrap();
            symlink(to.replace('#', "2"), &link).unwrap();
            assert!(!lock_is_true(&app), "{note}: the move is not in the lock");
            let err = refused(&app, &note);
            assert!(err.contains("drifted from Mind.lock"), "{note}: {err}");
            lock(&app);
            builds(&app, 43, &note);
        }
    }
}

/// Two names that are not UTF-8 are one text in the hash. They keep the order
/// of the older compilers. The hash is the one that such a compiler wrote.
#[cfg(target_os = "linux")]
#[test]
fn two_names_with_one_text_keep_their_order_in_the_hash() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let td = TempDir::new().unwrap();
    let toml =
        "[package]\nname = \"helper\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    write(td.path(), "Mind.toml", toml);
    write(td.path(), "src/main.mind", LIB_MAIN);
    for (name, text) in [(b"\xfe.txt", "2"), (b"\xff.txt", "1")] {
        fs::write(td.path().join(OsStr::from_bytes(name)), text).unwrap();
    }
    let hash = "b41ca8cc4e501edc8afd44564cc9bd589c1b0c3d697f4b11c32a576f11a65861";
    assert_eq!(compute_tree_sha256(td.path()).unwrap(), hash);
}

/// No lock ever covered `.git`. Such a package builds, as before.
#[test]
fn a_package_with_its_entry_in_git_still_builds() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let (app, _) = plant(td.path(), backend, "entry in .git");
        lock(&app);
        builds_42(&app, backend);
        assert!(lock_is_true(&app), "{backend}: the lock is stale");
    }
}

#[test]
fn a_lock_that_was_made_over_build_output_stays_true() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        let lib = td.path().join("lib");
        write(&lib, ".mind-build.lock", "");
        write(&lib, "target/release/helper", "output");
        lock(&app);
        // An older compiler hashed the whole folder.
        let whole = compute_tree_sha256(&lib).unwrap();
        let text = fs::read_to_string(app.join("Mind.lock")).unwrap();
        let old = text.replace(&locked_hash(&app), &whole);
        assert_ne!(old, text, "{backend}: the lock leaves nothing out");
        fs::write(app.join("Mind.lock"), old).unwrap();
        assert!(lock_is_true(&app), "{backend}: the lock is stale");
        builds_42(&app, backend);
        // It holds for that folder only.
        write(&lib, "src/helper.mind", &HELPER.replace("x + 1", "x + 2"));
        assert!(!lock_is_true(&app), "{backend}: a changed source");
        let err = refused(&app, backend);
        assert!(err.contains("drifted from Mind.lock"), "{backend}: {err}");
    }
}

#[test]
fn a_project_with_c_sources_keeps_the_whole_tree_in_its_lock() {
    let td = TempDir::new().unwrap();
    let app = two_packages(td.path(), "mlir");
    let c = "\n[targets.cpu]\nbackend = \"cpu\"\nnative_sources = [\"../lib/target/shim.c\"]\n";
    let text = manifest("app", "mlir", "src/main.mind", &format!("{DEPS}{c}"));
    write(&app, "Mind.toml", &text);
    let shim = |value: i64| {
        let text = format!("long shim_v(void) {{ return {value}; }}\n");
        write(td.path(), "lib/target/shim.c", &text);
    };
    shim(1);
    lock(&app);
    assert!(lock_is_true(&app));
    shim(2);
    assert!(!lock_is_true(&app), "a changed C source is not in the lock");
    if backends().contains(&"mlir") {
        let err = refused(&app, "a changed C source");
        assert!(err.contains("drifted from Mind.lock"), "{err}");
    }
}

#[test]
fn the_drift_error_names_a_file_that_was_added_at_the_root() {
    for backend in backends() {
        let td = TempDir::new().unwrap();
        let app = two_packages(td.path(), backend);
        lock(&app);
        let built = mindc(&td.path().join("lib"), &["build", "--out", "diag"]);
        assert!(built.status.success(), "{backend}: {}", stderr(&built));
        let err = refused(&app, backend);
        assert!(err.contains("drifted from Mind.lock"), "{backend}: {err}");
        assert!(err.contains("the added file 'diag'"), "{backend}: {err}");
        // With a second change the file is not the reason: it is not named.
        write(td.path(), "lib/src/helper.mind", LIB_MAIN);
        let err = refused(&app, backend);
        assert!(!err.contains("the added file"), "{backend}: {err}");
    }
}
