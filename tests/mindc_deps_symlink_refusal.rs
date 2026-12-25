// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Git dependency admission: a symlink anywhere in a fetched tree is refused (also a link named
//! like the cache sentinel), a git ref that starts with `-` is refused, and a refusal leaves no
//! cache directory and no `Mind.lock`. Path dependencies keep their old behaviour.
//!
//! Each refusal row is paired with a positive control (a clean dependency that locks and is
//! cached), so "no cache directory" cannot pass because the cache search finds nothing at all.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use libmind::deps::{
    FetchOpts, LockOpts, compute_tree_sha256, mindenv_cache_root, run_fetch, run_lock,
};
use tempfile::TempDir;

/// Tree hash of the fixture repository with no link (equals the value of the base compiler).
const CLEAN_TREE_SHA256: &str = "198872642f4441f22af204d0a936c8f20c2cb3e2bf09981737f5b118e7efc33f";

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

fn file_url(p: &Path) -> String {
    format!("file://{}", p.display())
}

/// A bare repo with one commit (`Mind.toml` + `src/main.mind`); returns (bare, work, sha).
fn make_repo(root: &Path) -> (PathBuf, PathBuf, String) {
    let (bare, work) = (root.join("dep.git"), root.join("work_repo"));
    fs::create_dir_all(&bare).unwrap();
    fs::create_dir_all(work.join("src")).unwrap();
    git(
        root,
        &[
            "init",
            "--bare",
            "--initial-branch=main",
            &bare.to_string_lossy(),
        ],
    );
    git(
        root,
        &["init", "--initial-branch=main", &work.to_string_lossy()],
    );
    git(&work, &["remote", "add", "origin", &bare.to_string_lossy()]);
    let toml = "[package]\nname = \"clean-lib\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    fs::write(work.join("Mind.toml"), toml).unwrap();
    fs::write(
        work.join("src/main.mind"),
        "fn add(a: i64, b: i64) -> i64 { a + b }\n",
    )
    .unwrap();
    git(&work, &["config", "user.email", "test@test.test"]);
    git(&work, &["config", "user.name", "Test"]);
    let sha = commit_all(&work, "init");
    (bare, work, sha)
}

fn commit_all(work: &Path, msg: &str) -> String {
    git(work, &["add", "-A"]);
    git(work, &["commit", "-m", msg]);
    git(work, &["push", "origin", "HEAD:main"]);
    git(work, &["rev-parse", "HEAD"])
}

fn app_with(root: &Path, dep_toml: &str) -> PathBuf {
    let app = root.join("app");
    fs::create_dir_all(app.join("src")).unwrap();
    fs::write(app.join("src/main.mind"), "fn main() -> i64 { 42 }\n").unwrap();
    let head =
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    fs::write(
        app.join("Mind.toml"),
        format!("{head}\n[dependencies]\n{dep_toml}\n"),
    )
    .unwrap();
    app
}

fn lock(app: &Path) -> Result<(), String> {
    let manifest = libmind::project::load_manifest(app).unwrap();
    run_lock(app, &manifest, &LockOpts::default()).map_err(|e| e.to_string())
}

fn fetch_lock(app: &Path, url: &str, rev: &str) -> Result<(), String> {
    let text = format!(
        "schema_version = 1\n[[dependencies]]\nname = \"d\"\nsource = \"git+{url}\"\nrev = \"{rev}\"\ntree_sha256 = \"0\"\n"
    );
    fs::write(app.join("Mind.lock"), text).unwrap();
    run_fetch(app, &FetchOpts::default()).map_err(|e| e.to_string())
}

/// True when any directory named `name` exists under the git cache (links are not followed).
fn cache_has(name: &str) -> bool {
    fn walk(dir: &Path, name: &str) -> bool {
        fs::read_dir(dir).into_iter().flatten().flatten().any(|e| {
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            is_dir && (e.file_name() == name || walk(&e.path(), name))
        })
    }
    walk(&mindenv_cache_root().unwrap().join("git"), name)
}

#[test]
fn clean_git_dep_locks_caches_and_keeps_its_tree_sha256() {
    let tmp = TempDir::new().unwrap();
    let (bare, work, sha) = make_repo(tmp.path());
    assert_eq!(compute_tree_sha256(&work).unwrap(), CLEAN_TREE_SHA256);
    let app = app_with(
        tmp.path(),
        &format!("d = {{ git = \"{}\", rev = \"{sha}\" }}", file_url(&bare)),
    );
    lock(&app).unwrap();
    let text = fs::read_to_string(app.join("Mind.lock")).unwrap();
    assert!(
        text.contains(CLEAN_TREE_SHA256),
        "lock must carry the unchanged tree hash: {text}"
    );
    assert!(
        cache_has(&sha),
        "positive control: a clean dependency is cached"
    );
}

#[test]
fn a_symlink_in_a_git_dep_is_refused_with_no_cache_no_lock_and_a_refused_retry() {
    let rows: [(&str, &str); 6] = [
        ("src/secret.mind", "FILE"),
        ("src/.mind_tree_sha256", "FILE"), // nested sentinel name
        (".mind_tree_sha256", "FILE"),     // top-level sentinel name
        ("src/gone.mind", "/nonexistent/target"),
        ("src/self", ".."),
        ("src/self2", ".."),
    ];
    for (rel, target) in rows {
        let tmp = TempDir::new().unwrap();
        let (bare, work, _) = make_repo(tmp.path());
        let canary = tmp.path().join("canary.txt");
        fs::write(&canary, "CANARY-SECRET").unwrap();
        let target = if target == "FILE" {
            canary.to_string_lossy().to_string()
        } else {
            target.to_string()
        };
        symlink(&target, work.join(rel)).unwrap();
        let sha = commit_all(&work, "add link");
        let url = file_url(&bare);
        let app = app_with(
            tmp.path(),
            &format!("d = {{ git = \"{url}\", rev = \"{sha}\" }}"),
        );
        let t0 = Instant::now();
        for attempt in 1..=2 {
            let err = lock(&app).unwrap_err();
            assert!(
                err.contains("refusing symlink"),
                "{rel} lock #{attempt}: {err}"
            );
            assert!(
                !app.join("Mind.lock").exists(),
                "{rel} lock #{attempt}: Mind.lock written"
            );
            assert!(
                !cache_has(&sha),
                "{rel} lock #{attempt}: partial cache folder"
            );
        }
        let err = fetch_lock(&app, &url, &sha).unwrap_err();
        assert!(err.contains("refusing symlink"), "{rel} fetch: {err}");
        assert!(!cache_has(&sha), "{rel} fetch: partial cache folder");
        // A walk that follows `src/self -> ..` does not end. Three git clones take 1.3 s in memory and
        // up to 6.5 s on a slow disk, so the limit is far from both.
        assert!(
            t0.elapsed().as_secs() < 60,
            "{rel}: refusal took {:?}",
            t0.elapsed()
        );
    }
}

#[test]
fn a_ref_that_starts_with_a_dash_is_refused_in_the_manifest_and_in_the_lock_file() {
    let tmp = TempDir::new().unwrap();
    let (bare, _work, sha) = make_repo(tmp.path());
    let url = file_url(&bare);
    for (k, v) in [
        ("rev", "-n"),
        ("rev", "--detach"),
        ("tag", "--help"),
        ("branch", "-b"),
    ] {
        let app = app_with(
            tmp.path(),
            &format!("d = {{ git = \"{url}\", {k} = \"{v}\" }}"),
        );
        let err = lock(&app).unwrap_err();
        assert!(err.contains("must not start with '-'"), "{k}={v}: {err}");
        assert!(
            !app.join("Mind.lock").exists(),
            "{k}={v}: Mind.lock written"
        );
        assert!(!cache_has(v), "{k}={v}: cache folder");
    }
    // Lock-file path: git itself would take `--detach` as an option and fetch the default tip.
    let app = app_with(tmp.path(), "");
    let err = fetch_lock(&app, &url, "--detach").unwrap_err();
    assert!(
        err.contains("must not start with '-'"),
        "lock-file --detach: {err}"
    );
    assert!(
        !cache_has("--detach"),
        "lock-file --detach filled the cache"
    );
    // Positive control: the same lock file with the real sha fetches into the cache.
    fetch_lock(&app, &url, &sha).unwrap();
    assert!(
        cache_has(&sha),
        "positive control: fetch with a real sha fills the cache"
    );
}

#[test]
fn a_path_dep_with_an_internal_link_keeps_locking() {
    let tmp = TempDir::new().unwrap();
    let lib = tmp.path().join("lib");
    fs::create_dir_all(lib.join("src")).unwrap();
    fs::write(
        lib.join("Mind.toml"),
        "[package]\nname = \"lib\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n",
    )
    .unwrap();
    fs::write(lib.join("src/main.mind"), "fn main() -> i64 { 42 }\n").unwrap();
    symlink("main.mind", lib.join("src/alias.mind")).unwrap();
    let app = app_with(tmp.path(), "lib = { path = \"../lib\" }");
    lock(&app).unwrap();
    assert!(
        fs::read_to_string(app.join("Mind.lock"))
            .unwrap()
            .contains("path:../lib")
    );
}
