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
use vid_source::{git_stdout, is_commit_id, pick_commit};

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
