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

/// An empty folder goes without a read right, a folder with no write right keeps its entries, and
/// the depth of a tree is not bound by the number of descriptors.
#[test]
fn remove_recursive_needs_no_read_right_for_an_empty_folder_and_few_descriptors() {
    use std::os::unix::fs::PermissionsExt;
    let dir = common::scratch_dir("std_fs_remove_rights");
    for name in ["empty", "inside", "kept", "deep"] {
        let path = dir.join(name);
        let _ = Command::new("chmod")
            .arg("-R")
            .arg("u+rwx")
            .arg(&path)
            .output();
        let _ = Command::new("rm").arg("-rf").arg(&path).status();
    }
    let mode = |path: &Path, bits: u32| {
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits)).expect("chmod");
    };
    for folder in [
        "empty",
        "inside/a/shut",
        "kept/shut/in",
        &format!("deep{}", "/d".repeat(200)),
    ] {
        std::fs::create_dir_all(dir.join(folder)).expect("tree");
    }
    mode(&dir.join("empty"), 0);
    mode(&dir.join("inside/a/shut"), 0o300);
    mode(&dir.join("kept/shut"), 0o500);
    let body = ["empty", "inside", "deep", "kept"].map(|name| {
        let path = dir.join(name).display().to_string();
        format!("    print(remove_recursive(string_addr(cpath(\"{path}\"))));\n")
    });
    let source = format!(
        "import std.fs;\nimport std.string;\n\nextern \"C\" {{\n    unsafe fn setrlimit(resource: i32, \
         limits: *const u8) -> i32;\n}}\n\nfn cpath(text: String) -> String {{\n    return \
         string_push_byte(string_push_str(string_new(), text), 0);\n}}\n\nfn main() -> i64 {{\n    \
         let limits: i64 = __mind_alloc(16);\n    __mind_store_i64(limits, 64);\n    \
         __mind_store_i64(limits + 8, 64);\n    print(setrlimit(7, limits as *const u8) as i64);\n\
         {}    return 0;\n}}\n",
        body.concat()
    );
    let Some(stdout) = build_and_run(&dir, source) else {
        return;
    };
    // The first line is the limit of 64 open files, resource 7 of Linux.
    let kept = dir.join("kept/shut/in").exists();
    if kept {
        mode(&dir.join("kept/shut"), 0o700);
        assert_eq!(stdout, "0\n1\n1\n1\n0\n");
    } else {
        assert_eq!(stdout, "0\n1\n1\n1\n1\n", "the superuser needs no right");
    }
    for name in ["empty", "inside", "deep"] {
        assert!(!dir.join(name).exists(), "{name} is gone");
    }
}

/// Each step of the removal names an entry of an open folder, and a link is never opened.
#[test]
fn remove_recursive_walks_by_open_folders() {
    let source = include_str!("../std/fs.mind");
    let from = source
        .find("fn fs_walk_open_levels(")
        .expect("the first helper");
    let to = source.find("// fs_rename").expect("the next function");
    let walk = &source[from..to];
    for call in [
        " opendir(",
        " unlink(",
        " rmdir(",
        " lstat(",
        " stat(",
        " open(",
        " remove_file(",
        " read_dir(",
    ] {
        assert!(!walk.contains(call), "a path call{call} in the removal");
    }
    let count = |text: &str, part: &str| text.matches(part).count();
    assert_eq!(
        count(walk, " mind_fs_walk_open("),
        2,
        "one way down and one way up"
    );
    assert_eq!(
        count(walk, " mind_fs_walk_remove(__mind_load_i64(parent), name"),
        2
    );
    assert_eq!(count(walk, " mind_fs_walk_remove("), 2);
    // The flags have other numbers on other systems, so the runtime names them.
    let runtime = include_str!("../runtime-support/mind_fs_stat.h");
    assert_eq!(count(runtime, "openat("), 1);
    assert_eq!(
        count(runtime, "O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW;"),
        1,
        "no link is opened"
    );
    assert_eq!(count(runtime, "unlinkat("), 1);
}
