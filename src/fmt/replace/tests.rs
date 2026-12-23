// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tests of the writer of a source.
//!
//! A save between the first read of a command and its write cannot be timed from outside, so the
//! writer calls [`before_the_second_read`] in a test build, and the test saves the file there.

use std::cell::RefCell;

use super::*;
use crate::check::{CheckOptions, run_check};
use crate::fmt::cli::run_fmt;

type Step = Box<dyn FnOnce()>;

thread_local! {
    static STEP: RefCell<Option<Step>> = const { RefCell::new(None) };
}

/// The step of the test, one time.
pub(super) fn before_the_second_read() {
    if let Some(step) = STEP.take() {
        step();
    }
}

/// `x + 1` needs the formatter, and the blanks at the line end need the lint rule.
const SOURCE: &str = "fn f(x: i64) -> i64 {\n    x+1  \n}\n";
const SAVED: &str = "fn saved_by_the_user() -> i64 { 1 }\n";

fn fmt(file: &str) -> i32 {
    run_fmt(&[file.to_string()], false, false, false, false)
}

fn fix(file: &str) -> i32 {
    run_check(&CheckOptions {
        paths: vec![file.to_string()],
        fix: true,
        ..CheckOptions::default()
    })
}

fn fix_with_no_fmt(file: &str) -> i32 {
    run_check(&CheckOptions {
        paths: vec![file.to_string()],
        fix: true,
        run_fmt: false,
        ..CheckOptions::default()
    })
}

#[test]
fn a_file_that_another_program_saves_during_the_run_keeps_that_text() {
    for (name, command) in [
        ("fmt", fmt as fn(&str) -> i32),
        ("check --fix", fix),
        ("check --fix --no-fmt", fix_with_no_fmt),
    ] {
        // The formatter in MIND writes there. Its case: `save_during_write` in tools/fmt_check.
        if name == "fmt" && cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            continue;
        }
        let dir = tempfile::tempdir().expect("temporary folder");
        let file = dir.path().join("a.mind");
        let operand = file.display().to_string();
        let read = || fs::read_to_string(&file).expect("read");
        // Control: with no other program the command writes, and ends with 0.
        fs::write(&file, SOURCE).expect("write");
        assert_eq!(command(&operand), 0, "{name}");
        assert_ne!(
            read(),
            SOURCE,
            "{name} wrote nothing, so the case below shows nothing"
        );

        fs::write(&file, SOURCE).expect("write");
        let saved = file.clone();
        STEP.set(Some(Box::new(move || {
            fs::write(saved, SAVED).expect("save");
        })));
        assert_eq!(command(&operand), 1, "{name}");
        assert!(STEP.take().is_none(), "{name} did not read a second time");
        assert_eq!(read(), SAVED, "{name}");
        let left = fs::read_dir(dir.path()).expect("list").count();
        assert_eq!(left, 1, "{name} left a temporary file");
    }
}

#[test]
fn the_refusal_says_that_the_file_changed() {
    let dir = tempfile::tempdir().expect("temporary folder");
    let file = dir.path().join("a.mind");
    fs::write(&file, SAVED).expect("write");
    let refusal = replace_source(&file, SOURCE, "new").expect_err("the file has another text");
    assert!(
        refusal.contains("cannot write: the file changed after it was read, so it stays"),
        "{refusal}"
    );
    replace_source(&file, SAVED, "new").expect("the text that was read");
    assert_eq!(fs::read_to_string(&file).expect("read"), "new");
    fs::remove_file(&file).expect("remove");
    replace_source(&file, "new", "newer").expect_err("a removed file does not come back");
    assert!(!file.exists());
}

#[cfg(unix)]
#[test]
fn a_write_keeps_the_link_the_mode_and_the_files_beside() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let dir = tempfile::tempdir().expect("temporary fixture directory");
    let real = dir.path().join("real.mind");
    let link = dir.path().join("link.mind");
    let beside = dir.path().join("link.mind.tmp");
    fs::write(&real, "fn f() { }").expect("write fixture");
    fs::write(&beside, "of the user").expect("write fixture");
    fs::set_permissions(&real, fs::Permissions::from_mode(0o600)).expect("set mode");
    symlink(&real, &link).expect("make link");

    replace_source(&link, "fn f() { }", "fn f() {\n}\n").expect("writes");

    assert_eq!(fs::read_to_string(&real).expect("read"), "fn f() {\n}\n");
    assert!(fs::symlink_metadata(&link).expect("stat").is_symlink());
    assert_eq!(
        fs::metadata(&real).expect("stat").permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(fs::read_to_string(&beside).expect("read"), "of the user");
}
