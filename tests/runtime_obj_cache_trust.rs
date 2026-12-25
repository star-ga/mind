// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The runtime-support object cache (`$XDG_CACHE_HOME/mind/runtime-obj`) is
//! linked only when the entry is the user's own, not writable by others, and
//! matches its recorded digest. Any other entry is a miss: clang compiles the
//! object again and the build still succeeds. The folder is created private.
//!
//! Needs the MLIR build route (`mlir-opt`, `mlir-translate`, `clang` on PATH).
//! Gate: `cargo test --features "std-surface mlir-build" --test runtime_obj_cache_trust`

#![cfg(all(target_os = "linux", feature = "mlir-build"))]

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use sha2::{Digest, Sha256};

const SRC: &str = "pub fn add1(x: i64) -> i64 {\n    return x + 1\n}\n";

fn build(work: &Path, cache: &Path) -> Output {
    std::fs::write(work.join("p.mind"), SRC).expect("write p.mind");
    let so = work.join("p.so");
    let _ = std::fs::remove_file(&so);
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["p.mind", "--emit-shared", "p.so"])
        .current_dir(work)
        .env("XDG_CACHE_HOME", cache)
        .env_remove("MINDC_RUNTIME_OBJ_CACHE")
        .output()
        .expect("spawn mindc")
}

fn assert_built(out: &Output, work: &Path, what: &str) {
    assert!(
        out.status.success() && work.join("p.so").is_file(),
        "{what}: rc {:?}\n{}{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// The one cached object after a first, successful build.
fn primed() -> (tempfile::TempDir, tempfile::TempDir, PathBuf) {
    let work = tempfile::tempdir().expect("work");
    let cache = tempfile::tempdir().expect("cache");
    assert_built(
        &build(work.path(), cache.path()),
        work.path(),
        "first build",
    );
    let dir = cache.path().join("mind").join("runtime-obj");
    let objs: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("runtime-obj folder")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "o"))
        .collect();
    assert_eq!(objs.len(), 1, "exactly one cached object: {objs:?}");
    let obj = objs.into_iter().next().expect("one object");
    (work, cache, obj)
}

fn plant(obj: &Path, bytes: &[u8]) {
    std::fs::write(obj, bytes).expect("plant object");
}

#[test]
fn cache_folder_is_private() {
    let (_work, _cache, obj) = primed();
    let mode = std::fs::metadata(obj.parent().expect("folder"))
        .expect("folder metadata")
        .permissions()
        .mode();
    assert_eq!(mode & 0o077, 0, "runtime-obj folder mode {mode:o}");
}

#[test]
fn a_changed_cached_object_is_not_linked() {
    let (work, cache, obj) = primed();
    plant(&obj, b"this is not an object file");
    assert_built(&build(work.path(), cache.path()), work.path(), "rebuild");
}

#[test]
fn a_cached_object_others_can_write_is_not_linked() {
    let (work, cache, obj) = primed();
    let junk: &[u8] = b"this is not an object file either";
    plant(&obj, junk);
    // A digest that matches the planted bytes: only the mode decides here.
    let digest: String = Sha256::digest(junk)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    std::fs::write(obj.with_extension("o.sha256"), digest).expect("sidecar");
    std::fs::set_permissions(&obj, std::fs::Permissions::from_mode(0o666)).expect("chmod");
    assert_built(&build(work.path(), cache.path()), work.path(), "rebuild");
}

/// The folder is reached through a link to a folder others can write, and it
/// holds a junk entry with a matching digest. The link is not followed.
#[test]
fn a_cache_folder_reached_through_a_link_is_not_used() {
    let (work, cache, obj) = primed();
    let dir = obj.parent().expect("folder").to_path_buf();
    let shared = cache.path().join("shared");
    std::fs::rename(&dir, &shared).expect("move folder");
    std::os::unix::fs::symlink(&shared, &dir).expect("link folder");
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o777)).expect("chmod");
    let junk: &[u8] = b"this is not an object file either";
    let planted = shared.join(obj.file_name().expect("name"));
    plant(&planted, junk);
    let digest: String = Sha256::digest(junk)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    std::fs::write(planted.with_extension("o.sha256"), digest).expect("sidecar");
    assert_built(&build(work.path(), cache.path()), work.path(), "rebuild");
}

#[test]
fn a_genuine_cached_object_is_reused() {
    let (work, cache, obj) = primed();
    let before = std::fs::read(&obj).expect("read object");
    let mtime = std::fs::metadata(&obj)
        .and_then(|m| m.modified())
        .expect("mtime");
    assert_built(
        &build(work.path(), cache.path()),
        work.path(),
        "second build",
    );
    let after_mtime = std::fs::metadata(&obj)
        .and_then(|m| m.modified())
        .expect("mtime");
    assert_eq!(
        mtime, after_mtime,
        "a verified entry is a hit, not a rewrite"
    );
    assert_eq!(before, std::fs::read(&obj).expect("read object"));
}
