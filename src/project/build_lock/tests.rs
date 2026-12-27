// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Unit tests for the project build lock and the manifest edit.

use super::{ManifestEdit, ProjectBuildLock};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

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

/// The lock of a project covers no other one, so an edit through a link to a manifest
/// outside the project root is refused and that file stays the same file.
#[cfg(unix)]
#[test]
fn a_manifest_outside_the_project_root_is_not_edited() {
    use std::os::unix::fs::{MetadataExt, symlink};
    let base = tempfile::tempdir().unwrap();
    let text = b"[package]\nname = \"other\"\n";
    for (folder, taken) in [("other", false), ("app/cfg", true)] {
        let (app, named) = (base.path().join("app"), base.path().join(folder));
        fs::create_dir_all(&named).unwrap();
        fs::create_dir_all(&app).unwrap();
        let (link, file) = (app.join("Mind.toml"), named.join("Mind.toml"));
        fs::write(&file, text).unwrap();
        // The open handle keeps the first inode in use.
        let first = fs::File::open(&file).unwrap();
        let before = first.metadata().unwrap().ino();
        let _ = fs::remove_file(&link);
        symlink(&file, &link).unwrap();
        let edit = ManifestEdit::replace(&link, Some(text.to_vec()), b"[build]\n");
        match edit {
            Ok(edit) => edit.restore().unwrap(),
            Err(e) => assert!(e.to_string().contains("outside the project root"), "{e}"),
        }
        let kept = fs::metadata(&file).unwrap().ino() == before;
        assert_eq!(kept, !taken, "{folder}: an edit publishes a new file");
        assert_eq!(fs::read(&file).unwrap(), text);
        assert!(link.is_symlink());
    }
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

/// Run `f` on a thread; a call that gives no answer within `secs` fails the test.
fn within<T: Send + 'static>(secs: u64, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(secs))
        .unwrap_or_else(|e| panic!("no answer within {secs} s: {e}"))
}

fn open_rw(path: &Path) -> fs::File {
    let mut options = fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    options.open(path).unwrap()
}

/// The bounded lock answers `false` once its limit has passed on a held lock, and
/// takes a free lock at once (R12-03).
#[test]
fn a_bounded_lock_gives_up_on_time() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("held.lock");
    let holder = open_rw(&path);
    fs2::FileExt::lock_exclusive(&holder).unwrap();
    let (waiter, start) = (open_rw(&path), Instant::now());
    let limit = Duration::from_millis(500);
    let (locked, waiter) = within(10, move || (super::try_lock_for(&waiter, limit), waiter));
    assert!(!locked.unwrap(), "a held lock was taken");
    assert!(
        start.elapsed() >= limit,
        "gave up after {:?}",
        start.elapsed()
    );
    // A program that another test starts now can hold a copy of the file: closing would not be enough.
    fs2::FileExt::unlock(&holder).unwrap();
    let locked = within(10, move || super::try_lock_for(&waiter, Duration::ZERO));
    assert!(locked.unwrap(), "a free lock was not taken");
}

/// The build lock waits in the kernel until the holder lets go, with one notice
/// once its delay has passed; a free lock is taken with no notice (R12-03).
#[test]
fn a_build_lock_wait_gives_one_notice_and_ends_when_the_holder_lets_go() {
    use super::lock_file::{NOTICE_AFTER, lock_waiting};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("held.lock");
    let holder = open_rw(&path);
    fs2::FileExt::lock_exclusive(&holder).unwrap();
    let (waiter, (said, heard), (done, result)) =
        (open_rw(&path), mpsc::channel(), mpsc::channel());
    let notice = Duration::from_millis(100);
    thread::spawn(move || {
        done.send(lock_waiting(&waiter, notice, move || {
            said.send(()).unwrap()
        }))
    });
    heard
        .recv_timeout(Duration::from_secs(5))
        .expect("no notice while the lock is held");
    assert!(
        result.recv_timeout(Duration::from_millis(300)).is_err(),
        "no wait"
    );
    drop(holder);
    let waited = result.recv_timeout(Duration::from_secs(5));
    waited.expect("the wait did not end").unwrap();
    assert!(heard.try_recv().is_err(), "a second notice");
    let (free, (said, heard)) = (open_rw(&dir.path().join("free.lock")), mpsc::channel());
    lock_waiting(&free, Duration::ZERO, move || said.send(()).unwrap()).unwrap();
    let late = heard.recv_timeout(Duration::from_millis(200));
    assert!(late.is_err(), "a notice for a free lock");
    assert_eq!(NOTICE_AFTER, Duration::from_secs(5));
}

/// A shared lock that another account holds on a published file delays the
/// publish lock by `BRIEF_WAIT` (2 s) and no more (D2-13, R12-03).
#[test]
fn a_shared_holder_delays_the_publish_lock_by_two_seconds_at_most() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("artifact");
    fs::write(&path, b"done").unwrap();
    let reader = fs::File::open(&path).unwrap();
    fs2::FileExt::lock_shared(&reader).unwrap();
    let file = open_rw(&path);
    let start = Instant::now();
    within(10, move || {
        crate::build::atomic_publish::lock_briefly(&file)
    })
    .unwrap();
    let waited = start.elapsed();
    assert_eq!(super::BRIEF_WAIT, Duration::from_secs(2));
    assert!(
        (2000..5000).contains(&waited.as_millis()),
        "waited {waited:?}"
    );
}

/// A lock file of mode 0644 (an older mindc made it so) with a shared lock on a
/// descriptor that another account opened before the upgrade.
#[cfg(unix)]
fn wide_lock_file_held_early(root: &Path) -> fs::File {
    use std::os::unix::fs::PermissionsExt;
    let path = root.join(".mind-build.lock");
    fs::write(&path, b"").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    let early = fs::File::open(&path).unwrap();
    fs2::FileExt::lock_shared(&early).unwrap();
    early
}

/// The early descriptor cannot stall a build: the lock file is replaced by a
/// new 0600 file, which still keeps two builds apart (R12-05).
#[cfg(unix)]
#[test]
fn an_early_descriptor_of_a_wide_lock_file_cannot_stall_the_build() {
    use std::os::unix::fs::MetadataExt;
    let dir = tempfile::tempdir().unwrap();
    let early = wide_lock_file_held_early(dir.path());
    let root = dir.path().to_path_buf();
    let first = within(10, move || ProjectBuildLock::acquire(&root)).unwrap();
    let md = fs::symlink_metadata(dir.path().join(".mind-build.lock")).unwrap();
    assert_eq!(md.mode() & 0o777, 0o600, "the new lock file");
    assert_ne!(
        md.ino(),
        early.metadata().unwrap().ino(),
        "the old file is the lock"
    );
    assert!(
        !dir.path().join(".mind-build.lock.new").exists(),
        "a side file is left"
    );
    let root = dir.path().to_path_buf();
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || tx.send(ProjectBuildLock::acquire(&root).map(drop)));
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "no wait"
    );
    drop(first);
    rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
}

/// Two builds that both find the wide file replace it in turn: their holds of
/// the build lock never overlap (R12-05).
#[cfg(unix)]
#[test]
fn two_builds_that_replace_the_lock_file_never_overlap() {
    let dir = tempfile::tempdir().unwrap();
    let _early = wide_lock_file_held_early(dir.path());
    let spans = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let builds: Vec<_> = (0..2)
        .map(|_| {
            let (root, spans) = (dir.path().to_path_buf(), spans.clone());
            thread::spawn(move || {
                let lock = ProjectBuildLock::acquire(&root).unwrap();
                let start = Instant::now();
                thread::sleep(Duration::from_millis(200));
                spans.lock().unwrap().push((start, Instant::now()));
                drop(lock);
            })
        })
        .collect();
    within(20, move || {
        builds.into_iter().for_each(|b| b.join().unwrap())
    });
    let mut spans = spans.lock().unwrap().clone();
    spans.sort();
    assert!(spans[0].1 <= spans[1].0, "two builds held the lock at once");
}
