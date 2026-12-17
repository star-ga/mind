// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Unit tests for the project build lock and the manifest edit.

use super::{ManifestEdit, ProjectBuildLock};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

#[test]
fn same_project_waits_for_the_existing_transaction() {
    let root = tempfile::tempdir().unwrap();
    let first = ProjectBuildLock::acquire(root.path()).unwrap();
    let path = root.path().to_path_buf();
    let (tx, rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let lock = ProjectBuildLock::acquire(&path).unwrap();
        tx.send(()).unwrap();
        drop(lock);
    });

    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
    drop(first);
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
}

#[test]
fn different_projects_do_not_share_a_lock() {
    let first_root = tempfile::tempdir().unwrap();
    let second_root = tempfile::tempdir().unwrap();
    let first = ProjectBuildLock::acquire(first_root.path()).unwrap();

    let second = ProjectBuildLock::acquire(second_root.path()).unwrap();

    drop(second);
    drop(first);
}

#[test]
fn an_error_releases_the_transaction() {
    fn fail_while_locked(root: &Path) -> io::Result<()> {
        let _lock = ProjectBuildLock::acquire(root)?;
        Err(io::Error::other("injected build failure"))
    }

    let root = tempfile::tempdir().unwrap();
    assert!(fail_while_locked(root.path()).is_err());
    let replacement = ProjectBuildLock::acquire(root.path()).unwrap();
    drop(replacement);
}

#[test]
fn target_cleanup_cannot_replace_the_held_lock_inode() {
    let root = tempfile::tempdir().unwrap();
    fs::create_dir(root.path().join("target")).unwrap();
    let first = ProjectBuildLock::acquire(root.path()).unwrap();
    fs::remove_dir_all(root.path().join("target")).unwrap();
    let path = root.path().to_path_buf();
    let (tx, rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        let lock = ProjectBuildLock::acquire(&path).unwrap();
        tx.send(()).unwrap();
        drop(lock);
    });

    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
    drop(first);
    rx.recv_timeout(Duration::from_secs(5)).unwrap();
    waiter.join().unwrap();
}

#[test]
fn manifest_edit_restores_exact_bytes_during_unwind() {
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("Mind.toml");
    let original = b"[build]\r\nentry='src/main.mind'\r\n";
    fs::write(&path, original).unwrap();
    let _lock = ProjectBuildLock::acquire(root.path()).unwrap();

    let result = std::panic::catch_unwind(|| {
        let _edit = ManifestEdit::replace(
            &path,
            Some(original.to_vec()),
            b"[build]\nentry = \"tests/probe.mind\"\n",
        )
        .unwrap();
        panic!("injected compiler panic");
    });

    assert!(result.is_err());
    assert_eq!(fs::read(path).unwrap(), original);
}

/// The search of `lock_cwd_project` sees a temporary manifest below a real
/// project: a live standalone build's (its lock held, then the file
/// removed and the lock released) or a killed build's leftover. Either way
/// the root it locked is no project, so the search runs again and locks
/// the real project. Read as a project, the live build's root has no
/// manifest any more (`manifest error: Failed to read <dir>/Mind.toml`).
#[test]
fn a_temporary_manifest_seen_by_the_search_is_no_project() {
    for live in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let above = dir.path().to_path_buf();
        fs::write(
            above.join("Mind.toml"),
            "[package]\nname = \"real\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        let sub = above.join("sub");
        fs::create_dir(&sub).unwrap();
        let held = live.then(|| ProjectBuildLock::acquire(&sub).unwrap());
        let manifest = sub.join("Mind.toml");
        fs::write(&manifest, super::temporary_manifest("alpha", "alpha.mind")).unwrap();
        let (seen_tx, seen_rx) = mpsc::channel();
        let (tx, rx) = mpsc::channel();
        let (probe, below, real) = (manifest.clone(), sub.clone(), above.clone());
        let search = thread::spawn(move || {
            let found = super::lock_searched_project(|| {
                let root = if probe.exists() { &below } else { &real };
                let _ = seen_tx.send(root.clone());
                Ok(root.clone())
            });
            let found = found.map(|lock| lock.root().to_path_buf());
            tx.send(found.map_err(|e| e.to_string())).unwrap();
        });
        let seen = seen_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        assert_eq!(
            seen, sub,
            "live {live}: the search did not see the manifest"
        );
        if let Some(held) = held {
            let early = rx.recv_timeout(Duration::from_millis(300)).ok();
            assert_eq!(early, None, "the search did not wait on the live build");
            fs::remove_file(&manifest).unwrap();
            drop(held);
        }
        let found = rx.recv_timeout(Duration::from_secs(10)).unwrap();
        search.join().unwrap();
        assert_eq!(found, Ok(above), "live {live}");
        assert!(
            !manifest.exists(),
            "live {live}: the manifest is still there"
        );
    }
}
