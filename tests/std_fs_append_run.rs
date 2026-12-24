// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.fs.append_string` RUNTIME gate: an append-only log without a
//! read-modify-write or a temp file.
//!
//! A native program writes "ab", then appends "cde" twice, the second time to
//! the existing file and once to a path that does not exist yet. The file
//! bytes are read back from Rust: appends land at end-of-file, never truncate,
//! and create a missing file; an unopenable path reports 0.
//!
//! `std.fs.remove_recursive` in the same way: the tree goes, and what a link of it names stays.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!                   --test std_fs_append_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::Path;
use std::process::Command;

fn program(log: &str, fresh: &str, bad: &str) -> String {
    format!(
        r#"import std.fs;
import std.string;

fn cpath(text: String) -> String {{
    return string_push_byte(string_push_str(string_new(), text), 0);
}}

fn main() -> i64 {{
    let log: String = cpath("{log}");
    let fresh: String = cpath("{fresh}");
    let bad: String = cpath("{bad}");
    let head: String = "ab";
    let tail: String = "cde";
    let w0: i64 = write_string(string_addr(log), string_addr(head), string_len(head));
    let a1: i64 = append_string(string_addr(log), string_addr(tail), string_len(tail));
    let a2: i64 = append_string(string_addr(log), string_addr(tail), string_len(tail));
    let a3: i64 = append_string(string_addr(fresh), string_addr(tail), string_len(tail));
    let a4: i64 = append_string(string_addr(bad), string_addr(tail), string_len(tail));
    print(w0);
    print(a1);
    print(a2);
    print(a3);
    print(a4);
    return 0;
}}
"#
    )
}

/// Build `source` as a project in `dir`, run it, and give its output. `None`: no MLIR tools here.
fn build_and_run(dir: &Path, source: String) -> Option<String> {
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"fa\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"fa\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\n",
    )
    .expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), source).expect("write main.mind");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(dir)
        .output()
        .expect("run mindc build");
    if !common::gate::compiled("std_fs_append_run", &out) {
        return None;
    }
    let run = Command::new(dir.join("target").join("debug").join("fa"))
        .output()
        .expect("run the built executable");
    let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
    assert_eq!(run.status.code(), Some(0), "stdout {stdout:?}");
    Some(stdout)
}

#[test]
fn append_string_appends_creates_and_reports_failure() {
    let dir = common::scratch_dir("std_fs_append_run");
    let log = dir.join("log.txt");
    let fresh = dir.join("fresh.txt");
    let bad = dir.join("missing-dir").join("x.txt");
    let _ = std::fs::remove_file(&log);
    let _ = std::fs::remove_file(&fresh);
    let source = program(
        &log.display().to_string(),
        &fresh.display().to_string(),
        &bad.display().to_string(),
    );
    let Some(stdout) = build_and_run(&dir, source) else {
        return;
    };
    assert_eq!(
        stdout, "1\n1\n1\n1\n0\n",
        "write, three appends, one refusal"
    );
    assert_eq!(std::fs::read(&log).expect("read log"), b"abcdecde");
    assert_eq!(std::fs::read(&fresh).expect("read fresh"), b"cde");
    assert!(
        !bad.exists(),
        "a path under a missing directory is not created"
    );
}

#[test]
fn remove_recursive_removes_the_tree_and_no_link_target() {
    use std::os::unix::fs::symlink;
    let dir = common::scratch_dir("std_fs_remove_run");
    let (tree, outside) = (dir.join("tree"), dir.join("outside"));
    for name in ["tree", "outside", "top_link"] {
        let _ = Command::new("rm").arg("-rf").arg(dir.join(name)).status();
    }
    std::fs::create_dir_all(tree.join("a/b/c")).expect("tree");
    std::fs::create_dir_all(&outside).expect("outside");
    std::fs::write(outside.join("keep.txt"), b"keep").expect("outside file");
    for file in ["one.txt", "a/two.txt", "a/b/.three", "a/b/c/four"] {
        std::fs::write(tree.join(file), b"x").expect("tree file");
    }
    symlink(&outside, tree.join("a/to_outside")).expect("link to a folder");
    symlink(outside.join("keep.txt"), tree.join("a/b/to_file")).expect("link to a file");
    symlink("nowhere", tree.join("dangling")).expect("dangling link");
    symlink(&outside, dir.join("top_link")).expect("link as the argument");
    let call = |name: &str| {
        format!(
            "    print(remove_recursive(string_addr(cpath(\"{}\"))));\n",
            dir.join(name).display()
        )
    };
    let source = format!(
        "import std.fs;\nimport std.string;\n\nfn cpath(text: String) -> String {{\n    return \
         string_push_byte(string_push_str(string_new(), text), 0);\n}}\n\nfn main() -> i64 {{\n\
         {}{}{}    return 0;\n}}\n",
        call("tree"),
        call("top_link"),
        call("tree")
    );
    let Some(stdout) = build_and_run(&dir, source) else {
        return;
    };
    assert_eq!(
        stdout, "1\n1\n0\n",
        "the tree, the link, a tree that is gone"
    );
    assert!(!tree.exists());
    assert!(dir.join("top_link").symlink_metadata().is_err());
    let kept = std::fs::read(outside.join("keep.txt")).expect("the target of a link stays");
    assert_eq!(kept, b"keep");
}

/// Below its first folder the removal names each entry by an open folder. A path from the top could
/// lead out of the tree when a folder is replaced by a link between two steps.
#[test]
fn remove_recursive_walks_by_open_folders() {
    let source = include_str!("../std/fs.mind");
    let body = |name: &str| {
        let head = format!("fn {name}(");
        let from = source.find(&head).unwrap_or_else(|| panic!("no {head}"));
        let text = &source[from + head.len()..];
        text[..text.find("\n}\n").expect("the end of the function")].to_string()
    };
    let steps = ["fs_remove_entries", "fs_empty_dir", "fs_remove_at"].map(body);
    for step in &steps {
        for call in [
            " opendir(",
            " unlink(",
            " rmdir(",
            " lstat(",
            " stat(",
            " open(",
            " remove_file(",
            " remove_recursive(",
            " read_dir(",
        ] {
            assert!(!step.contains(call), "a path call{call} in: {step}");
        }
    }
    assert!(steps[1].contains("openat(dirfd as i32, name as *const u8, fs_walk_flags() as i32"));
    assert!(steps[2].contains("unlinkat(dirfd as i32, name as *const u8, 0)"));
    assert!(body("remove_recursive").contains("fs_empty_dir(0 - 100, path_addr)"));
}
