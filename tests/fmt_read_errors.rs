// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` and `mindc check` name the path and the error when a read fails.
#![cfg(unix)]

use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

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

/// The exit status and all text of `mindc` with `args` in the folder `dir`. A command that waits is
/// ended after a minute and fails the test.
fn mindc(dir: &Path, args: &[&str], mode: Option<&str>) -> (Option<i32>, String) {
    let log = dir.with_extension("log");
    let sink = std::fs::File::create(&log).expect("log");
    let mut cmd = Command::new(common::mindc_bin());
    cmd.args(args)
        .current_dir(dir)
        .env_remove("MINDC_MIND_TOOLS");
    cmd.envs(mode.map(|m| ("MINDC_MIND_TOOLS", m)));
    cmd.stdout(sink.try_clone().expect("log")).stderr(sink);
    let mut child = cmd.spawn().expect("run mindc");
    let start = Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("wait") {
            break status;
        }
        if start.elapsed() > Duration::from_secs(60) {
            child.kill().and_then(|()| child.wait()).expect("end mindc");
            panic!("{args:?} does not end");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let text = std::fs::read_to_string(&log).expect("log");
    (status.code(), text)
}

fn pipe(path: &Path) {
    let made = Command::new("mkfifo").arg(path).status();
    assert!(made.expect("mkfifo").success());
}

/// Only a regular file is read, also when its name comes from a folder. A pipe with no writer has
/// no end.
#[test]
fn a_name_in_a_folder_that_is_no_regular_file_is_refused_at_once() {
    let dir = common::scratch_dir("fmt_read_pipe");
    pipe(&dir.join("x.mind"));
    std::fs::write(dir.join("y.mind"), "fn f() {\n}\n").expect("write");
    let fmt_words = "x.mind: cannot read: it is no regular file";
    let mut rows = vec![
        (["fmt", "--check", "."], None, fmt_words),
        (
            ["check", "--no-lint", "."],
            None,
            "x.mind: it is no regular file",
        ),
    ];
    // A build without the tools written in MIND does not know the word `compare`.
    if cfg!(feature = "std-surface") {
        rows.push((["fmt", "--check", "."], Some("compare"), fmt_words));
    }
    for (args, mode, words) in rows {
        let (code, text) = mindc(&dir, &args, mode);
        assert_eq!(code, Some(1), "{args:?}: {text}");
        assert!(text.contains(words), "{args:?}: {text}");
    }
}

/// `mindc test` and `mindc doc` walk a folder too.
#[test]
fn a_walk_for_tests_or_pages_reads_only_a_regular_file() {
    let dir = common::scratch_dir("test_doc_pipe");
    pipe(&dir.join("x.mind"));
    let source = "#[test]\nfn holds() -> bool {\n    1 == 1\n}\n";
    std::fs::write(dir.join("y.mind"), source).expect("write");
    for (command, code) in [("test", 0), ("doc", 1)] {
        let (found, text) = mindc(&dir, &[command, "."], None);
        assert_eq!(found, Some(code), "{command}: {text}");
        let words = "x.mind: it is no regular file";
        let doc_words = "x.mind: cannot read: it is no regular file";
        assert!(
            text.contains(words) || text.contains(doc_words),
            "{command}: {text}"
        );
    }
}

/// A folder with its own project boundary and one source with the layout of `mindc fmt`.
fn small_folder(name: &str) -> PathBuf {
    let dir = common::scratch_dir(name);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::write(dir.join("a.mind"), "fn f() {\n}\n").expect("write");
    dir
}

/// The files beside the sources follow the same rule: a manifest stops the command, and an ignore
/// file gives no rules.
#[test]
fn a_project_file_that_is_no_regular_file_is_not_read() {
    let dir = small_folder("read_ignore_pipe");
    pipe(&dir.join(".gitignore"));
    let (code, text) = mindc(&dir, &["check", "."], None);
    assert_eq!(code, Some(0), "{text}");
    let note = ".gitignore gives no rules: it is no regular file";
    assert!(text.contains(note), "{text}");

    let dir = small_folder("read_manifest_pipe");
    pipe(&dir.join("Mind.toml"));
    for args in [
        ["fmt", "--check", "a.mind"],
        ["check", "--no-lint", "a.mind"],
        ["check", "--no-fmt", "a.mind"],
        ["check", "--fix", "a.mind"],
        ["build", "--release", "a.mind"],
    ] {
        let (code, text) = mindc(&dir, &args, None);
        // A manifest that does not load is a wrong use of `mindc build`: status 2.
        let want = if args[0] == "build" { 2 } else { 1 };
        assert_eq!(code, Some(want), "{args:?}: {text}");
        let words = "Mind.toml: it is no regular file";
        assert!(text.contains(words), "{args:?}: {text}");
    }
}

/// `mindc check` refuses an option of the format out of its range, also a number that no field of
/// the manifest can hold. Without the format pass nothing reads the option.
#[test]
fn a_check_names_an_option_of_the_format_out_of_its_range() {
    for value in ["0", "17", "256", "-1", "16"] {
        let dir = small_folder("check_format_range");
        let head = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";
        let manifest = format!("{head}[mindcraft.format]\nindent_width = {value}\n");
        std::fs::write(dir.join("Mind.toml"), manifest).expect("write");
        let want = i32::from(value != "16");
        for args in [
            ["check", "a.mind", "--no-lint"],
            ["check", "a.mind", "--fix"],
        ] {
            let (code, text) = mindc(&dir, &args, None);
            assert_eq!(code, Some(want), "{value} {args:?}: {text}");
            let is_named = text.contains("`indent_width` must be 1 to 16");
            assert_eq!(is_named, want == 1, "{value} {args:?}: {text}");
        }
        let (code, text) = mindc(&dir, &["check", "a.mind", "--no-fmt"], None);
        assert_eq!(code, Some(0), "{value}: {text}");
    }
}
