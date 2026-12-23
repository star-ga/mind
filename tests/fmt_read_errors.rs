// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` names the path, the operation and the error of the system when a read fails.
#![cfg(unix)]

use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;

mod common;

/// The exit status and the messages of `mindc fmt` with `args` in the folder `dir`.
fn fmt(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(common::mindc_bin())
        .arg("fmt")
        .args(args)
        .current_dir(dir)
        .output()
        .expect("run mindc fmt");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn reason(errno: i32) -> String {
    std::io::Error::from_raw_os_error(errno).to_string()
}

#[test]
fn a_path_that_cannot_be_read_is_not_called_missing() {
    let dir = common::scratch_dir("fmt_read_errors");
    symlink("loop.mind", dir.join("loop.mind")).expect("link");
    let too_many = reason(libc::ELOOP);
    for (operand, want) in [
        (
            "loop.mind",
            format!("error[fmt]: loop.mind: cannot read: {too_many}\n"),
        ),
        // The same entry, found in its folder.
        (
            ".",
            format!("error[fmt]: ./loop.mind: cannot read: {too_many}\n"),
        ),
        (
            "none.mind",
            "error[fmt]: 'none.mind' does not exist\n".into(),
        ),
        (
            "/dev/null",
            "error[fmt]: '/dev/null' is no file and no folder\n".into(),
        ),
    ] {
        assert_eq!(fmt(&dir, &[operand]), (Some(1), want), "{operand}");
    }
}

/// With another indent width each file would change, so the command stops before the first one.
#[test]
fn a_project_file_that_cannot_be_read_stops_the_command() {
    let dir = common::scratch_dir("fmt_read_project");
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::create_dir_all(dir.join("Mind.toml")).expect("a folder with that name");
    let source = "fn f() {\n  a\n}\n";
    std::fs::write(dir.join("a.mind"), source).expect("write");
    let (code, text) = fmt(&dir, &["a.mind"]);
    assert_eq!(code, Some(1), "{text}");
    assert!(text.starts_with("error[fmt]: cannot read "), "{text}");
    let end = format!("Mind.toml: {}\n", reason(libc::EISDIR));
    assert!(text.ends_with(&end), "{text}");
    let after = std::fs::read_to_string(dir.join("a.mind")).expect("read");
    assert_eq!(after, source);
}
