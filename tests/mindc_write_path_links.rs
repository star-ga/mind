// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Source write paths never follow a planted link: `mindc fmt` and `mindc check --fix`.
//!
//! * A link at the old temporary name (`a.mind.tmp`, `a.mind.fix.tmp`) leaves its target as it
//!   was; the file the command writes is a plain file.
//!
//! A `.mind` file that is itself a link stays a link: `src/fmt/replace/tests.rs`.
//!
//! Each refusal row has a control with no link (the file is written, status 0). The control is
//! what shows that "the victim is unchanged" cannot pass because the command did nothing.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

const DRIFT: &str = "fn add(a: i64, b: i64) -> i64 {\n    a  +  b\n}\n";
const CANON: &str = "fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n";
const VICTIM: &str = "ORIGINAL-VICTIM\n";

fn mindc(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(dir)
        .output()
        .expect("spawn mindc")
}

fn text(out: &[u8]) -> String {
    String::from_utf8_lossy(out).into_owned()
}

fn is_link(p: &Path) -> bool {
    fs::symlink_metadata(p).unwrap().file_type().is_symlink()
}

fn is_plain_file(p: &Path) -> bool {
    let md = fs::symlink_metadata(p).unwrap();
    md.is_file() && !md.file_type().is_symlink()
}

/// `root/src/a.mind` (drifted) and `root/victim` (a file outside `src`).
fn tree(root: &Path) {
    fs::create_dir_all(root.join("src")).unwrap();
    fs::write(root.join("src/a.mind"), DRIFT).unwrap();
    fs::write(root.join("victim"), VICTIM).unwrap();
}

/// (writer name, old temporary name, arguments).
const WRITERS: [(&str, &str, &[&str]); 2] = [
    ("fmt", "a.mind.tmp", &["fmt", "src"]),
    (
        "check --fix",
        "a.mind.fix.tmp",
        &["check", "--fix", "src/a.mind"],
    ),
];

#[test]
fn a_link_at_the_old_temporary_name_is_not_written_through() {
    for (writer, tmp_name, args) in WRITERS {
        let td = TempDir::new().unwrap();
        let root = td.path();
        tree(root);
        symlink("../victim", root.join("src").join(tmp_name)).unwrap();
        let out = mindc(root, args);
        let msg = format!("{writer}: {} {}", text(&out.stdout), text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{msg}");
        assert_eq!(
            fs::read_to_string(root.join("victim")).unwrap(),
            VICTIM,
            "{msg}"
        );
        assert!(is_plain_file(&root.join("src/a.mind")), "{msg}");
        assert_eq!(
            fs::read_to_string(root.join("src/a.mind")).unwrap(),
            CANON,
            "{msg}"
        );
        assert!(
            is_link(&root.join("src").join(tmp_name)),
            "{msg}: the planted link was removed"
        );
    }
}

#[test]
fn control_without_a_link_the_file_is_formatted_and_the_status_is_0() {
    for (writer, _, args) in WRITERS {
        let td = TempDir::new().unwrap();
        tree(td.path());
        let out = mindc(td.path(), args);
        let msg = format!("{writer}: {}", text(&out.stderr));
        assert_eq!(out.status.code(), Some(0), "{msg}");
        assert_eq!(
            fs::read_to_string(td.path().join("src/a.mind")).unwrap(),
            CANON,
            "{msg}"
        );
        assert!(is_plain_file(&td.path().join("src/a.mind")), "{msg}");
    }
}
