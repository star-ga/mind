// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build never opens a link at a path it writes, and never deletes a file it
//! did not make.
//!
//! One rule per class, each pinned end to end through the `mindc` binary and
//! asserted on a path OUTSIDE the project (bytes, mode and size of a file that
//! exists, or the absence of a file that does not):
//!
//! 1. Every file the build writes in place (the runtime-JIT wrapper source, the
//!    linked artifact, the shared library, the relocatable object, the project
//!    lock, the temporary manifest) is written to a plain file: a link at that
//!    path is replaced, and a dangling link does not create the file it names.
//! 2. A build that fails deletes only a file it made: an earlier file at the
//!    artifact path is left alone.
//!
//! The cases that need the MLIR tools route their absence through
//! `gate::skipped` (fail-closed under `MIND_BENCH_REQUIRE=1`): a counted
//! `ran=0`, never a silent pass.

#![cfg(all(unix, feature = "std-surface", feature = "mlir-build"))]

mod common;
use common::gate;

const TARGET: &str = "mindc_build_leaf_links";

use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 { return 7; }\n";
/// A source the native compiler refuses, so the build falls back to the
/// runtime-JIT wrapper on the MLIR route.
const BROKEN: &str = "fn main() -> i64 { return 7; }\nfn broken( -> i64 { 0 }\n";
/// Names a missing `mlir-opt`: the MLIR route cannot compile any module and
/// falls back to the wrapper, with or without the tools installed.
const NO_MLIR_OPT: &[(&str, &str)] = &[("MLIR_OPT", "/nonexistent/mlir-opt")];

fn mindc() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mindc"))
}

fn project(scratch: &Path, name: &str, backend: &str, source: &str) -> PathBuf {
    let root = scratch.join(name);
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(
        root.join("Mind.toml"),
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\nbackend = \"{backend}\"\n"
        ),
    )
    .unwrap();
    fs::write(root.join("src/main.mind"), source).unwrap();
    root
}

fn run(cwd: &Path, args: &[&str], env: &[(&str, &str)]) -> Output {
    let home = cwd.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    let mut cmd = Command::new(mindc());
    cmd.args(args)
        .current_dir(cwd)
        .env("HOME", &home)
        .env("XDG_CACHE_HOME", home.join(".cache"))
        .env_remove("MINDC_TRUST_DIR");
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.output().expect("spawn mindc")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn mlir_tools_present() -> bool {
    let from_env = |var: &str| std::env::var_os(var).is_some_and(|p| Path::new(&p).is_file());
    let on_path = |tool: &str| {
        std::env::var_os("PATH")
            .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(tool).is_file()))
    };
    let ok = (from_env("MLIR_OPT") || on_path("mlir-opt"))
        && (from_env("MLIR_TRANSLATE") || on_path("mlir-translate"))
        && (from_env("CLANG") || on_path("clang"));
    if !ok {
        gate::skipped(TARGET, "MLIR tools are not installed");
    }
    ok
}

/// An existing outside file, mode 0600, and its (bytes, mode, size).
fn outside_file(scratch: &Path, name: &str) -> (PathBuf, (Vec<u8>, u32, u64)) {
    let path = scratch.join(name);
    fs::write(&path, "ORIGINAL CONTENT\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    let md = fs::metadata(&path).unwrap();
    let snap = (fs::read(&path).unwrap(), md.mode() & 0o7777, md.len());
    (path, snap)
}

fn snapshot(path: &Path) -> (Vec<u8>, u32, u64) {
    let md = fs::metadata(path).unwrap();
    (fs::read(path).unwrap(), md.mode() & 0o7777, md.len())
}

fn link_at(root: &Path, rel: &str, to: &Path) {
    let leaf = root.join(rel);
    fs::create_dir_all(leaf.parent().unwrap()).unwrap();
    symlink(to, leaf).unwrap();
}

/// A plain file now stands where a link was planted.
fn assert_plain_file(root: &Path, rel: &str) {
    let md = fs::symlink_metadata(root.join(rel)).unwrap();
    assert!(md.file_type().is_file(), "{rel} is not a plain file");
}

// ---------------------------------------------------------------------------
// Rule 1: a write in place never goes through a link
// ---------------------------------------------------------------------------

#[test]
fn fallback_wrapper_source_link_is_replaced_not_followed() {
    let td = TempDir::new().unwrap();
    let (outside, before) = outside_file(td.path(), "outside_c");
    let root = project(td.path(), "pw", "mlir", BROKEN);
    link_at(&root, "target/obj/main.c", &outside);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    // The build stops at the link refusal of a fallback object: it MUST have
    // reached the wrapper write, so the control is the refusal line itself.
    assert_ne!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the wrapper write was not reached: {}",
        stderr(&out)
    );
    assert_eq!(
        snapshot(&outside),
        before,
        "the wrapper was written through the link"
    );
}

#[test]
fn fallback_wrapper_source_dangling_link_creates_nothing_outside() {
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_c");
    let root = project(td.path(), "pd", "mlir", BROKEN);
    link_at(&root, "target/obj/main.c", &target);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the wrapper write was not reached: {}",
        stderr(&out)
    );
    assert!(!target.exists(), "the build created the file a link names");
}

#[test]
fn fallback_object_dangling_link_creates_nothing_outside() {
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_o");
    let root = project(td.path(), "pq", "mlir", BROKEN);
    link_at(&root, "target/obj/main.o", &target);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the wrapper object was not reached: {}",
        stderr(&out)
    );
    assert!(
        !target.exists(),
        "the C compiler created the file a link names"
    );
}

#[test]
fn mlir_artifact_dangling_link_creates_nothing_outside() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_exe");
    let root = project(td.path(), "pe", "mlir", MAIN7);
    link_at(&root, "target/debug/pe", &target);
    let out = run(&root, &["build"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(!target.exists(), "the linker created the file a link names");
    assert_plain_file(&root, "target/debug/pe");
}

#[test]
fn mlir_shared_library_dangling_link_creates_nothing_outside() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_so");
    let root = project(td.path(), "ps", "mlir", MAIN7);
    link_at(&root, "target/debug/libps.so", &target);
    let out = run(&root, &["build", "--emit", "cdylib"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(!target.exists(), "the linker created the file a link names");
    assert_plain_file(&root, "target/debug/libps.so");
}

#[test]
fn mlir_relocatable_object_dangling_link_creates_nothing_outside() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_obj");
    let root = project(td.path(), "po", "mlir", MAIN7);
    // `--emit object` links `target/debug/<name>` and then renames it to `.o`.
    link_at(&root, "target/debug/po", &target);
    let out = run(&root, &["build", "--emit", "object"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(!target.exists(), "the linker created the file a link names");
    assert_plain_file(&root, "target/debug/po.o");
}

#[test]
fn project_lock_dangling_link_creates_nothing_outside() {
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_lock");
    // The MLIR route takes the project lock before it looks for a tool.
    let root = project(td.path(), "pl", "mlir", MAIN7);
    link_at(&root, ".mind-build.lock", &target);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the build did not get past the lock: {}",
        stderr(&out)
    );
    assert!(!target.exists(), "the lock was opened through the link");
    assert_plain_file(&root, ".mind-build.lock");
}

#[test]
fn project_lock_file_link_is_replaced_not_opened() {
    let td = TempDir::new().unwrap();
    let (outside, before) = outside_file(td.path(), "outside_lock");
    let root = project(td.path(), "pk", "mlir", MAIN7);
    link_at(&root, ".mind-build.lock", &outside);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the build did not get past the lock: {}",
        stderr(&out)
    );
    assert_eq!(snapshot(&outside), before);
    assert_plain_file(&root, ".mind-build.lock");
}

#[test]
fn temporary_manifest_dangling_link_creates_nothing_outside() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let target = td.path().join("outside_new_manifest");
    let dir = td.path().join("pm");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("main.mind"), MAIN7).unwrap();
    symlink(&target, dir.join("Mind.toml")).unwrap();
    let out = run(&dir, &["build", "--backend", "mlir", "main.mind"], &[]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(
        !target.exists(),
        "the manifest was written through the link"
    );
}

// ---------------------------------------------------------------------------
// Rule 2: a failed build deletes only the file at its own artifact path
// ---------------------------------------------------------------------------

#[test]
fn a_failed_build_deletes_only_the_file_at_its_artifact_path() {
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "pf", "mlir", MAIN7);
    let debug = root.join("target/debug");
    fs::create_dir_all(&debug).unwrap();
    fs::write(debug.join("pf"), "EARLIER BUILD\n").unwrap();
    fs::write(debug.join("other"), "NOT THE ARTIFACT\n").unwrap();
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert_ne!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the build did not reach the link step: {}",
        stderr(&out)
    );
    assert!(!debug.join("pf").exists(), "a stale artifact was left");
    assert_eq!(
        fs::read(debug.join("other")).expect("a file that is not the artifact was deleted"),
        b"NOT THE ARTIFACT\n"
    );
}

#[test]
fn a_failed_build_unlinks_a_link_at_its_artifact_path_and_keeps_its_target() {
    let td = TempDir::new().unwrap();
    let (outside, before) = outside_file(td.path(), "outside_artifact");
    let root = project(td.path(), "pu", "mlir", MAIN7);
    link_at(&root, "target/debug/pu", &outside);
    let out = run(&root, &["build"], NO_MLIR_OPT);
    assert_ne!(out.status.code(), Some(0), "{}", stderr(&out));
    assert!(
        stderr(&out).contains("runtime-JIT fallback"),
        "the build did not reach the link step: {}",
        stderr(&out)
    );
    assert!(
        fs::symlink_metadata(root.join("target/debug/pu")).is_err(),
        "the link at the artifact path was left"
    );
    assert_eq!(snapshot(&outside), before, "the delete followed the link");
}
