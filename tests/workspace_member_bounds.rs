// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `[workspace]` member and exclude patterns from a cloned repo: bounded cost,
//! and a member outside the workspace root resolves (the warning is a case of
//! `release_notices_project.rs`).

use std::fs;
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use libmind::workspace::{WorkspaceError, WorkspaceMember, resolve_workspace_members};
use tempfile::TempDir;

fn write_package(dir: &Path, name: &str) {
    fs::create_dir_all(dir).unwrap();
    let text = format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n");
    fs::write(dir.join("Mind.toml"), text).unwrap();
}

fn write_root(root: &Path, members: &str, exclude: &str) {
    let text = format!("[workspace]\nmembers = [\"{members}\"]\nexclude = [\"{exclude}\"]\n");
    fs::write(root.join("Mind.toml"), text).unwrap();
}

/// Resolve on a worker thread; a run past `limit` fails the test instead of
/// hanging it.
fn resolve_within(root: &Path, limit: Duration) -> Result<Vec<WorkspaceMember>, WorkspaceError> {
    let (tx, rx) = mpsc::channel();
    let root = root.to_path_buf();
    thread::spawn(move || {
        let _ = tx.send(resolve_workspace_members(&root));
    });
    rx.recv_timeout(limit)
        .unwrap_or_else(|_| panic!("workspace resolution ran longer than {limit:?}"))
}

const LIMIT: Duration = Duration::from_secs(10);

#[test]
fn a_long_member_pattern_is_a_manifest_error_not_a_stack_overflow() {
    let tmp = TempDir::new().unwrap();
    write_package(&tmp.path().join("m"), "m");
    write_root(tmp.path(), &format!("{}x", "**".repeat(1_000_000)), "none");
    let err = resolve_within(tmp.path(), LIMIT).unwrap_err();
    assert!(matches!(err, WorkspaceError::ManifestError(_)), "{err}");
    assert!(err.to_string().contains("4096"), "{err}");
}

#[test]
fn a_long_exclude_pattern_is_a_manifest_error() {
    let tmp = TempDir::new().unwrap();
    write_package(&tmp.path().join("m"), "m");
    write_root(tmp.path(), "m", &"*".repeat(5000));
    let err = resolve_within(tmp.path(), LIMIT).unwrap_err();
    assert!(err.to_string().contains("4096"), "{err}");
}

#[test]
fn a_member_pattern_at_the_limit_matches_in_linear_time() {
    let tmp = TempDir::new().unwrap();
    write_package(&tmp.path().join("a".repeat(40)), "aa");
    write_package(&tmp.path().join("m"), "m");
    // `*a` x 20 then `b`: 41 bytes, never matches the 40-`a` folder.
    let members = format!("{}b", "*a".repeat(20));
    write_root(tmp.path(), &members, "none");
    assert!(resolve_within(tmp.path(), LIMIT).unwrap().is_empty());
    // The same shape at the length limit, as a member and as an exclude.
    let long = format!("{}b", "*a".repeat(2047));
    write_root(tmp.path(), &long, "none");
    assert!(resolve_within(tmp.path(), LIMIT).unwrap().is_empty());
    write_root(tmp.path(), "*", &long);
    let names: Vec<String> = resolve_within(tmp.path(), LIMIT)
        .unwrap()
        .into_iter()
        .map(|m| m.name)
        .collect();
    assert_eq!(names, ["aa", "m"]);
}

#[test]
fn a_deep_star_pattern_keeps_its_meaning() {
    let tmp = TempDir::new().unwrap();
    for dir in ["lib_one", "lib_two", "other"] {
        write_package(&tmp.path().join(dir), dir);
    }
    write_root(tmp.path(), "lib_*", "**two");
    let names: Vec<String> = resolve_within(tmp.path(), LIMIT)
        .unwrap()
        .into_iter()
        .map(|m| m.name)
        .collect();
    assert_eq!(names, ["lib_one"]);
}

/// `members` gets the folder that holds both the root `ws` and a package `other`.
fn assert_resolves_outside(members: impl Fn(&Path) -> String) {
    let outer = TempDir::new().unwrap();
    let root = outer.path().join("ws");
    fs::create_dir_all(root.join("m")).unwrap();
    write_package(&outer.path().join("other"), "other");
    let members = members(outer.path());
    write_root(&root, &members, "none");
    let got = resolve_within(&root, LIMIT).unwrap_or_else(|e| panic!("{members:?}: {e}"));
    let other = outer.path().join("other").canonicalize().unwrap();
    let roots: Vec<_> = got.iter().map(|m| m.root.canonicalize().unwrap()).collect();
    assert_eq!(roots, [other], "{members:?}");
}

#[test]
fn a_member_outside_the_root_resolves() {
    assert_resolves_outside(|_| "../other".into());
    assert_resolves_outside(|_| "../oth*".into());
    assert_resolves_outside(|_| "m/../../other".into());
    assert_resolves_outside(|outer| outer.join("other").to_string_lossy().replace('\\', "/"));
}

#[cfg(unix)]
#[test]
fn a_member_link_to_a_folder_outside_the_root_resolves() {
    for members in ["link", "l*"] {
        assert_resolves_outside(|outer| {
            let link = outer.join("ws/link");
            std::os::unix::fs::symlink(outer.join("other"), link).unwrap();
            members.into()
        });
    }
}
