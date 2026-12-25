// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `mindc clean --cache` removes only `.cache` folders that are inside the
//! project: a link under `target/` is never followed.

use super::{clean_all_caches, clean_cache};
use crate::project::{BuildTarget, OptimizeLevel};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn project(td: &TempDir) -> PathBuf {
    let root = td.path().join("proj");
    fs::create_dir_all(&root).unwrap();
    root
}

/// Make `<dir>/.cache/objects` and return `<dir>/.cache`.
fn dot_cache(dir: &Path) -> PathBuf {
    let cache = dir.join(".cache");
    fs::create_dir_all(cache.join("objects")).unwrap();
    cache
}

#[test]
fn clean_all_caches_does_not_follow_a_link_under_target() {
    let td = TempDir::new().unwrap();
    let root = project(&td);
    let level1 = dot_cache(&td.path().join("out1/x"));
    let level2 = dot_cache(&td.path().join("out2"));
    fs::create_dir_all(root.join("target/cpu")).unwrap();
    symlink(td.path().join("out1"), root.join("target/h")).unwrap();
    symlink(td.path().join("out2"), root.join("target/cpu/lnk")).unwrap();
    let own = dot_cache(&root.join("target/cpu/debug"));
    clean_all_caches(&root).unwrap();
    assert!(level1.is_dir(), "a .cache behind target/h was removed");
    assert!(
        level2.is_dir(),
        "a .cache behind target/cpu/lnk was removed"
    );
    assert!(!own.exists(), "control: the project's own .cache must go");
}

#[test]
fn clean_all_caches_refuses_a_target_link_that_leads_outside() {
    let td = TempDir::new().unwrap();
    let root = project(&td);
    let outside = dot_cache(&td.path().join("outside/cpu/debug"));
    symlink(td.path().join("outside"), root.join("target")).unwrap();
    assert!(clean_all_caches(&root).is_err());
    assert!(outside.is_dir(), "a .cache outside the project was removed");
}

#[test]
fn clean_cache_does_not_follow_a_linked_profile_parent() {
    let td = TempDir::new().unwrap();
    let root = project(&td);
    let outside = dot_cache(&td.path().join("outside/debug"));
    fs::create_dir_all(root.join("target")).unwrap();
    symlink(td.path().join("outside"), root.join("target/cpu")).unwrap();
    assert!(clean_cache(&root, BuildTarget::Cpu, OptimizeLevel::Debug).is_err());
    assert!(outside.is_dir(), "a .cache outside the project was removed");
}

#[test]
fn clean_cache_removes_its_own_cache_and_accepts_an_absent_one() {
    let td = TempDir::new().unwrap();
    let root = project(&td);
    clean_cache(&root, BuildTarget::Cpu, OptimizeLevel::Debug).unwrap();
    let own = dot_cache(&root.join("target/cpu/debug"));
    clean_cache(&root, BuildTarget::Cpu, OptimizeLevel::Debug).unwrap();
    assert!(!own.exists());
}
