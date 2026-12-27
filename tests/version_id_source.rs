// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A source tree that stands inside another repository, or
//! sees another repository through a preset `GIT_DIR`, never prints that
//! repository's commit. Reads the pure choice of `build_support/vid_source.rs`.

mod common;

#[allow(dead_code)]
#[path = "../build_support/vid_source.rs"]
mod vid_source;

use std::process::Command;
use vid_source::{git_rerun_paths, git_stdout, is_commit_id, pick_commit, tracked_dirty};

const OUTER: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const ENV: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn unknown() -> (String, bool) {
    ("unknown".to_string(), false)
}

#[test]
fn a_prefix_inside_another_repository_takes_the_env_value_or_unknown() {
    let prefix = Some("vendor/pkg/\n");
    assert_eq!(
        pick_commit(prefix, Some(OUTER), Some(ENV)),
        (ENV.to_string(), false)
    );
    assert_eq!(pick_commit(prefix, Some(OUTER), None), unknown());
    assert_eq!(
        pick_commit(prefix, Some(OUTER), Some("not-an-id")),
        unknown()
    );
}

#[test]
fn an_empty_prefix_gives_the_head_and_lets_git_count() {
    let got = pick_commit(Some("\n"), Some(&format!("{OUTER}\n")), Some(ENV));
    assert_eq!(got, (OUTER.to_string(), true));
}

#[test]
fn no_git_or_a_head_that_is_not_an_id_never_gives_a_head() {
    assert_eq!(pick_commit(None, None, None), unknown());
    assert_eq!(
        pick_commit(None, Some(OUTER), Some(ENV)),
        (ENV.to_string(), false)
    );
    assert_eq!(pick_commit(Some(""), Some("HEAD"), None), unknown());
    assert!(is_commit_id(OUTER) && !is_commit_id(&OUTER.to_uppercase()));
}

/// The child run of the next test: `GIT_DIR` names another repository, and the
/// folder is not inside any repository, so git must report nothing at all.
fn child_sees_no_repository() {
    let dir = common::scratch_dir("vid-source-plain");
    let head = git_stdout(&dir, &["rev-parse", "HEAD"]);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(head, None, "a preset GIT_DIR must not reach the child git");
}

#[test]
fn a_preset_git_dir_does_not_reach_the_child_git() {
    if std::env::var_os("VID_SOURCE_CHILD").is_some() {
        return child_sees_no_repository();
    }
    let outer = common::scratch_dir("vid-source-outer");
    let git = |args: &[&str]| Command::new("git").current_dir(&outer).args(args).output();
    assert!(git(&["init", "-q"]).expect("git init").status.success());
    let commit = ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q"];
    let commit = [&commit[..], &["--allow-empty", "-m", "outer"]].concat();
    assert!(git(&commit).expect("git commit").status.success());
    let out = Command::new(std::env::current_exe().expect("test exe"))
        .args(["a_preset_git_dir_does_not_reach_the_child_git", "--exact"])
        .env("VID_SOURCE_CHILD", "1")
        .env("GIT_DIR", outer.join(".git"))
        .output()
        .expect("spawn the child test");
    std::fs::remove_dir_all(&outer).ok();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child: {text}"
    );
}

/// The child run of the next test: the environment sets one git setting.
fn child_sees_no_setting() {
    let dir = common::scratch_dir("vid-source-setting");
    git_ok(&dir, &["init", "-q"]);
    let seen = git_stdout(&dir, &["config", "--get", "vid.probe"]);
    let control = Command::new("git")
        .current_dir(&dir)
        .args(["config", "--get", "vid.probe"])
        .output();
    std::fs::remove_dir_all(&dir).ok();
    let control = control.expect("spawn git").stdout;
    assert_eq!(control, b"outside\n", "control: a plain git sees it");
    assert_eq!(seen, None, "a setting of the environment reached git");
}

#[test]
fn a_git_setting_of_the_environment_does_not_reach_the_child_git() {
    if std::env::var_os("VID_SOURCE_CHILD").is_some() {
        return child_sees_no_setting();
    }
    let name = "a_git_setting_of_the_environment_does_not_reach_the_child_git";
    let out = Command::new(std::env::current_exe().expect("test exe"))
        .args([name, "--exact"])
        .env("VID_SOURCE_CHILD", "1")
        .env("GIT_CONFIG_COUNT", "1")
        .env("GIT_CONFIG_KEY_0", "vid.probe")
        .env("GIT_CONFIG_VALUE_0", "outside")
        .output()
        .expect("spawn the child test");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child: {text}"
    );
}

/// A tracked file with the assume-unchanged or the skip-worktree bit is read by its bytes:
/// equal bytes are clean and new bytes are dirty, where `git status` prints nothing.
#[test]
fn a_change_in_a_file_with_an_index_bit_is_dirty() {
    for bit in ["--assume-unchanged", "--skip-worktree"] {
        let dir = common::scratch_dir(&format!("vid-index-bit{bit}"));
        git_ok(&dir, &["init", "-q", "-b", "main"]);
        std::fs::create_dir(dir.join("sub")).expect("mkdir");
        let file = dir.join("sub/a b.txt");
        std::fs::write(&file, "one\n").expect("write");
        std::fs::write(dir.join("c.txt"), "one\n").expect("write");
        git_ok(&dir, &["add", "."]);
        git_ok(&dir, &["commit", "-q", "-m", "one"]);
        git_ok(&dir, &["update-index", bit, "sub/a b.txt"]);
        assert!(!tracked_dirty(&dir), "{bit}: equal bytes");
        std::fs::write(&file, "two\n").expect("write");
        assert_eq!(plain_status(&dir), "", "{bit}: control, git is silent");
        assert!(tracked_dirty(&dir), "{bit}: new bytes");
        std::fs::remove_file(&file).expect("rm");
        let sparse = bit == "--skip-worktree";
        assert_eq!(tracked_dirty(&dir), !sparse, "{bit}: no file");
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// Run `git` in `dir` with a fixed identity; the call must succeed. Returns stdout.
fn git_ok(dir: &std::path::Path, args: &[&str]) -> String {
    let id = ["-c", "user.name=t", "-c", "user.email=t@t"];
    let out = Command::new("git")
        .current_dir(dir)
        .args(id)
        .args(args)
        .output()
        .expect("spawn git");
    assert!(out.status.success(), "git {args:?}: {out:?}");
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// The newest change time under `path`, folders included: the rule cargo applies to a
/// `rerun-if-changed` path. A path that does not exist panics, because cargo counts
/// it as changed on every call (BUILDRS-PACKED-REFS).
fn newest_mtime(path: &std::path::Path) -> std::time::SystemTime {
    let meta = std::fs::metadata(path).unwrap_or_else(|e| panic!("watched {path:?}: {e}"));
    let mut newest = meta.modified().expect("mtime");
    if meta.is_dir() {
        for entry in std::fs::read_dir(path).expect("read_dir") {
            newest = newest.max(newest_mtime(&entry.expect("entry").path()));
        }
    }
    newest
}

/// The paths the build script lists now (HEAD and a ref at least), and their newest time.
fn listed(root: &std::path::Path) -> (Vec<String>, std::time::SystemTime) {
    let paths = git_rerun_paths(root);
    assert!(
        paths.len() >= 2,
        "HEAD and a ref must be watched: {paths:?}"
    );
    let newest = newest_of(root, &paths);
    (paths, newest)
}

fn newest_of(root: &std::path::Path, paths: &[String]) -> std::time::SystemTime {
    paths
        .iter()
        .map(|p| newest_mtime(&root.join(p)))
        .max()
        .expect("a watched path")
}

/// BUILDRS-PACKED-REFS, the clone forms. Each emitted path exists (a missing one rebuilds
/// the crate on every call), and a new commit, or `git update-ref` of the branch, moves
/// the newest time of the paths listed BEFORE the change. Cargo keeps the list of the last
/// build, not the list after the change, so a ref file that only the later list would
/// watch gives a stale commit in `--version` (the mutant that drops the nearest-folder walk).
#[test]
fn each_clone_form_watches_only_existing_paths_and_sees_a_new_ref() {
    for form in ["loose", "packed", "nested", "detached", "reftable"] {
        let dir = common::scratch_dir(&format!("vid-refs-{form}"));
        let branch = if form == "nested" { "feat/x" } else { "main" };
        let init = ["init", "-q", "-b", branch];
        if form == "reftable" {
            let out = Command::new("git")
                .current_dir(&dir)
                .args(init)
                .arg("--ref-format=reftable")
                .output();
            if !out.is_ok_and(|o| o.status.success()) {
                // deferred: this git has no reftable format - upgrade path: run on git 2.45 or newer.
                eprintln!("deferred: git has no reftable format, form skipped");
                std::fs::remove_dir_all(&dir).ok();
                continue;
            }
        } else {
            git_ok(&dir, &init);
        }
        git_ok(&dir, &["commit", "-q", "--allow-empty", "-m", "one"]);
        match form {
            "packed" | "nested" => drop(git_ok(&dir, &["pack-refs", "--all", "--prune"])),
            "detached" => drop(git_ok(&dir, &["checkout", "-q", "--detach"])),
            _ => {}
        }
        let packed = form == "packed" || form == "nested";
        assert_eq!(dir.join(".git/packed-refs").exists(), packed);
        assert_eq!(dir.join(".git/reftable").exists(), form == "reftable");
        let ref_file = dir.join(".git/refs/heads").join(branch).exists();
        assert_eq!(
            ref_file,
            form == "loose" || form == "detached",
            "form {form}: loose ref file"
        );
        let (paths_one, before) = listed(&dir);
        if !ref_file && form != "detached" {
            // No ref file: the nearest path of `.git/refs` (a folder, a file in reftable) is watched.
            assert!(
                paths_one.iter().any(|p| p.starts_with(".git/refs/")),
                "form {form}: the path of the missing ref file is watched: {paths_one:?}"
            );
        }
        for name in ["HEAD", "index", "packed-refs", "reftable"] {
            let path = format!(".git/{name}");
            assert_eq!(
                paths_one.contains(&path),
                dir.join(&path).exists(),
                "form {form}: {path} is watched exactly when it exists: {paths_one:?}"
            );
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
        git_ok(&dir, &["commit", "-q", "--allow-empty", "-m", "two"]);
        let after_commit = newest_of(&dir, &paths_one);
        assert!(
            after_commit > before,
            "form {form}: a new commit is not seen by {paths_one:?}"
        );
        let head = git_ok(&dir, &["rev-parse", "HEAD"]);
        let parent = git_ok(&dir, &["rev-parse", "HEAD^"]);
        let (paths_two, before_ref) = listed(&dir);
        std::thread::sleep(std::time::Duration::from_millis(50));
        let target = if form == "detached" {
            "HEAD".to_string()
        } else {
            format!("refs/heads/{branch}")
        };
        git_ok(&dir, &["update-ref", &target, &parent]);
        assert_ne!(git_ok(&dir, &["rev-parse", "HEAD"]), head);
        let after_ref = newest_of(&dir, &paths_two);
        assert!(
            after_ref > before_ref,
            "form {form}: update-ref is not seen by {paths_two:?}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// The bytes and the change time of `.git/index`.
fn index_state(dir: &std::path::Path) -> (Vec<u8>, std::time::SystemTime) {
    let path = dir.join(".git/index");
    let time = std::fs::metadata(&path).and_then(|m| m.modified());
    (
        std::fs::read(&path).expect("read index"),
        time.expect("index time"),
    )
}

/// BUILDRS-PACKED-REFS, round 3: the git reads of the build script write no file of the
/// repository. The build script watches `.git/index`, and a plain `git status` writes that
/// file when a tracked file has another time and the same bytes. Cargo then saw its own
/// watched path change and built the crate again on the next call. The control in the same
/// test is the plain call: when it does not write, the test setup is wrong and the test fails.
#[test]
fn the_git_reads_of_the_build_script_do_not_write_the_index() {
    let dir = common::scratch_dir("vid-index-write");
    git_ok(&dir, &["init", "-q", "-b", "main"]);
    let file = dir.join("a.txt");
    std::fs::write(&file, "one\n").expect("write");
    git_ok(&dir, &["add", "a.txt"]);
    git_ok(&dir, &["commit", "-q", "-m", "one"]);
    // Another time, the same bytes, no sleep: git must read the file again to know that.
    let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
    let handle = std::fs::File::options().write(true).open(&file);
    handle.expect("open").set_modified(old).expect("set time");
    let before = index_state(&dir);
    assert_eq!(
        git_stdout(&dir, &["status", "--porcelain"]).as_deref(),
        Some(""),
        "the file keeps its bytes, so the tree is clean"
    );
    assert!(!git_rerun_paths(&dir).is_empty(), "paths are listed");
    assert!(!tracked_dirty(&dir), "the tracked file keeps its bytes");
    assert!(
        index_state(&dir) == before,
        "a git read of the build script wrote .git/index"
    );
    let control = Command::new("git")
        .current_dir(&dir)
        .args(["status", "--porcelain"])
        .env_remove("GIT_OPTIONAL_LOCKS")
        .output()
        .expect("spawn git");
    assert!(
        control.status.success() && control.stdout.is_empty(),
        "{control:?}"
    );
    assert!(
        index_state(&dir) != before,
        "control: a plain git status did not write .git/index, so the setup proves nothing"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// The lines of `git status --porcelain` (the plain call, the control of a leg).
fn plain_status(dir: &std::path::Path) -> String {
    git_stdout(dir, &["status", "--porcelain"]).expect("git status")
}

/// BUILDRS-PACKED-REFS, round 4: the dirty flag reads only what the build script watches,
/// the index and the bytes of each tracked file. Each leg gives the value of
/// `tracked_dirty` and, where the plain call differs, its control. A control that does not
/// hold fails the test.
#[test]
fn the_dirty_flag_reads_tracked_files_and_the_index_only() {
    let dir = common::scratch_dir("vid-dirty-input");
    git_ok(&dir, &["init", "-q", "-b", "main"]);
    std::fs::create_dir_all(dir.join("sub")).expect("mkdir");
    let (a, b) = (dir.join("a.txt"), dir.join("sub/b.txt"));
    std::fs::write(&a, "one\n").expect("write a");
    std::fs::write(&b, "two\n").expect("write b");
    git_ok(&dir, &["add", "."]);
    git_ok(&dir, &["commit", "-q", "-m", "one"]);
    assert!(!tracked_dirty(&dir), "leg 1: clean");
    // Leg 2: an untracked file in the root and one in a sub folder.
    let (u1, u2) = (dir.join("u1.txt"), dir.join("sub/u2.txt"));
    std::fs::write(&u1, "x\n").expect("write u1");
    std::fs::write(&u2, "x\n").expect("write u2");
    let plain = plain_status(&dir);
    assert_eq!(
        plain.lines().filter(|l| l.starts_with("??")).count(),
        2,
        "{plain}"
    );
    assert!(!tracked_dirty(&dir), "leg 2: untracked files are no input");
    std::fs::remove_file(&u1).expect("rm u1");
    std::fs::remove_file(&u2).expect("rm u2");
    // Leg 3: the execute bit of a tracked file, the bytes stay.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |m| std::fs::set_permissions(&a, std::fs::Permissions::from_mode(m));
        mode(0o755).expect("chmod +x");
        let file_mode = git_stdout(&dir, &["config", "core.fileMode"]);
        if file_mode.as_deref().map(str::trim) == Some("false") {
            // deferred: core.fileMode is false here, so the plain call has no control - upgrade path: a file system with mode bits.
            eprintln!("deferred: core.fileMode is false, leg 3 has no control");
        } else {
            let plain = plain_status(&dir);
            assert!(plain.contains(" M a.txt"), "control of leg 3: {plain:?}");
        }
        assert!(!tracked_dirty(&dir), "leg 3: a mode bit is no input");
        mode(0o644).expect("chmod -x");
    }
    // Leg 4: new bytes, then the old bytes again.
    std::fs::write(&a, "new\n").expect("write");
    assert!(tracked_dirty(&dir), "leg 4: new bytes");
    std::fs::write(&a, "one\n").expect("write");
    assert!(!tracked_dirty(&dir), "leg 4: the old bytes");
    // Leg 5: new bytes and `git add`, then `git reset --hard`.
    std::fs::write(&a, "new\n").expect("write");
    git_ok(&dir, &["add", "a.txt"]);
    assert!(tracked_dirty(&dir), "leg 5: staged bytes");
    git_ok(&dir, &["reset", "-q", "--hard"]);
    assert!(!tracked_dirty(&dir), "leg 5: after reset --hard");
    // Leg 6: a tracked file removed, then restored.
    std::fs::remove_file(&b).expect("rm b");
    assert!(tracked_dirty(&dir), "leg 6: a removed file");
    git_ok(&dir, &["checkout", "-q", "--", "sub/b.txt"]);
    assert!(!tracked_dirty(&dir), "leg 6: restored");
    // Leg 7: a mode change that is in the index.
    git_ok(&dir, &["update-index", "--chmod=+x", "a.txt"]);
    assert!(tracked_dirty(&dir), "leg 7: update-index --chmod");
    std::fs::remove_dir_all(&dir).ok();
    // Leg 8: a folder whose `.git` is a file that names no repository.
    let bad = common::scratch_dir("vid-dirty-gitfile");
    std::fs::write(bad.join(".git"), "gitdir: /nonexistent\n").expect("write .git");
    assert!(
        git_stdout(&bad, &["status"]).is_none(),
        "control of leg 8: git fails"
    );
    assert!(tracked_dirty(&bad), "leg 8: a failed git call is dirty");
    std::fs::remove_dir_all(&bad).ok();
}

/// BUILDRS-PACKED-REFS, round 5: a removed tracked file is watched by its nearest folder
/// that exists (the root folder as `.`). So no listed path is missing, and a restore with
/// the old file time and no index write moves the time of the paths listed BEFORE it.
#[test]
fn a_removed_tracked_file_is_watched_by_a_folder_that_exists() {
    let dir = common::scratch_dir("vid-removed");
    git_ok(&dir, &["init", "-q", "-b", "main"]);
    std::fs::create_dir_all(dir.join("sub")).expect("mkdir");
    for f in ["a.txt", "sub/b.txt", "sub/c.txt"] {
        std::fs::write(dir.join(f), "one\n").expect("write");
    }
    git_ok(&dir, &["add", "."]);
    git_ok(&dir, &["commit", "-q", "-m", "one"]);
    let wait = || std::thread::sleep(std::time::Duration::from_millis(50));
    let set = |want: &[&str]| {
        let got: Vec<String> = vid_source::tracked_rerun_paths(&dir).into_iter().collect();
        assert_eq!(got, want, "the watched paths");
        (newest_of(&dir, &got), got)
    };
    set(&["a.txt", "sub/b.txt", "sub/c.txt"]);
    // Leg 2: a file of a sub folder is moved away, then moved back (it keeps its old time).
    let (b, away) = (dir.join("sub/b.txt"), dir.join(".git/b.away"));
    wait();
    std::fs::rename(&b, &away).expect("move b away");
    assert!(tracked_dirty(&dir), "leg 2: a removed file");
    let (before, listed) = set(&["a.txt", "sub", "sub/c.txt"]);
    wait();
    std::fs::rename(&away, &b).expect("move b back");
    assert!(!tracked_dirty(&dir), "leg 2: the tree is clean again");
    assert!(newest_mtime(&b) < before, "control: the old file time");
    assert!(newest_of(&dir, &listed) > before, "leg 2: not seen");
    // Leg 3: entries of the root are removed, and the root folder is watched as `.`.
    std::fs::remove_file(dir.join("a.txt")).expect("rm a");
    set(&[".", "sub/b.txt", "sub/c.txt"]);
    std::fs::remove_dir_all(dir.join("sub")).expect("rm sub");
    set(&["."]);
    std::fs::remove_dir_all(&dir).ok();
}
