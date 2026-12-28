// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.fs` kind, size, mode and time of a file, on every system it runs on.
//!
//! The layout of `struct stat` differs between systems and processors, so std
//! reads none of it: `runtime-support/mind_fs_stat.h` reads each field by name.
//! One table of files is answered twice, by the platform (`std::fs::metadata`)
//! and by MIND: first by the support function compiled alone with the C
//! compiler of the host, then by a built MIND program.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!                   --test std_fs_kind_run`

#![cfg(unix)]

mod common;

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, UNIX_EPOCH};

/// A directory, two regular files, a path that is absent, a link to each kind,
/// and a character device.
fn table(dir: &Path) -> Vec<PathBuf> {
    let sub = dir.join("sub");
    let data = dir.join("data.bin");
    let empty = dir.join("empty");
    std::fs::create_dir_all(&sub).expect("sub");
    std::fs::write(&data, vec![7u8; 12345]).expect("data");
    std::fs::write(&empty, b"").expect("empty");
    let file = std::fs::File::options().write(true).open(&data);
    let when = UNIX_EPOCH + Duration::from_secs(1_234_567_890);
    file.expect("open data").set_modified(when).expect("time");
    let to_sub = dir.join("to_sub");
    let to_data = dir.join("to_data");
    for (target, link) in [(&sub, &to_sub), (&data, &to_data)] {
        let _ = std::fs::remove_file(link);
        std::os::unix::fs::symlink(target, link).expect("symlink");
    }
    let absent = dir.join("absent");
    vec![
        sub,
        data,
        empty,
        absent,
        to_sub,
        to_data,
        "/dev/null".into(),
    ]
}

/// `[found, size, mode, mtime]` as the platform reports them.
fn platform_row(meta: std::io::Result<std::fs::Metadata>) -> [i64; 4] {
    match meta {
        Ok(m) => [1, m.size() as i64, i64::from(m.mode() & 0xFFFF), m.mtime()],
        Err(_) => [0; 4],
    }
}

fn row_line(row: [i64; 4]) -> String {
    format!("{} {} {} {}\n", row[0], row[1], row[2], row[3])
}

#[test]
fn std_declares_no_call_of_one_system_layout() {
    let std_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
    let mut bad = Vec::new();
    let mut seen = 0;
    for entry in std::fs::read_dir(std_dir).expect("std/") {
        let path = entry.expect("entry").path();
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        seen += 1;
        let mut names = vec!["stat", "lstat", "fstat", "fstatat", "readdir"];
        // `open` takes a variable argument list, and its flag values differ.
        if path.ends_with("fs.mind") {
            names.push("open");
        }
        for name in names {
            if text.contains(&format!("unsafe fn {name}(")) {
                bad.push(format!("{}: {name}", path.display()));
            }
        }
    }
    assert!(seen > 20, "read only {seen} std files");
    assert!(bad.is_empty(), "std reads a layout of one system: {bad:?}");
}

/// The status record that a system call fills has the layout of its system: no function of std
/// that gets one loads a field of it.
#[test]
fn no_function_of_std_loads_a_field_of_a_status_record() {
    let std_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
    let (mut bad, mut calls) = (Vec::new(), 0);
    for entry in std::fs::read_dir(std_dir).expect("std/") {
        let path = entry.expect("entry").path();
        let text = std::fs::read_to_string(&path).unwrap_or_default();
        for function in text.split("\n}\n") {
            let code: Vec<&str> = function
                .lines()
                .map(|line| line.split("//").next().unwrap_or_default())
                .collect();
            let code = code.join("\n");
            // `mind_fs_stat` writes three words of its own.
            let asks = ["fstat(", "fstatat(", "statx("]
                .iter()
                .any(|call| code.contains(call));
            calls += usize::from(asks);
            if asks && code.contains("__mind_load") {
                let name = code.split("fn ").nth(1).unwrap_or_default();
                let name = name.split('(').next().unwrap_or_default();
                bad.push(format!("{}: {name}", path.display()));
            }
        }
    }
    assert!(calls >= 4, "found only {calls} functions that ask for one");
    assert!(bad.is_empty(), "a field at a fixed place: {bad:?}");
}

#[test]
fn support_function_agrees_with_the_platform() {
    let dir = common::scratch_dir("std_fs_kind_c");
    let header = Path::new(env!("CARGO_MANIFEST_DIR")).join("runtime-support/mind_fs_stat.h");
    let main_c = dir.join("main.c");
    std::fs::write(
        &main_c,
        format!(
            "#include <stdio.h>\n#include \"{}\"\n\
             int main(int argc, char **argv) {{\n\
             for (int i = 1; i < argc; i++) for (int64_t follow = 0; follow < 2; follow++) {{\n\
             int64_t out[3] = {{9, 9, 9}};\n\
             int64_t r = mind_fs_stat((int64_t)(uintptr_t)argv[i], follow, (int64_t)(uintptr_t)out);\n\
             printf(\"%d %lld %lld %lld\\n\", r == 0, (long long)out[0], (long long)out[1], (long long)out[2]);\n\
             }}\n return 0;\n}}\n",
            header.display()
        ),
    )
    .expect("main.c");
    let exe = dir.join("table");
    let cc = Command::new("cc")
        .arg("-DMIND_FS_STAT")
        .arg(&main_c)
        .arg("-o")
        .arg(&exe)
        .output()
        .expect("run cc");
    assert!(
        cc.status.success(),
        "cc: {}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let paths = table(&dir);
    let run = Command::new(&exe).args(&paths).output().expect("run table");
    let want: String = paths
        .iter()
        .flat_map(|p| {
            [
                platform_row(std::fs::symlink_metadata(p)),
                platform_row(std::fs::metadata(p)),
            ]
        })
        .map(row_line)
        .collect();
    assert_eq!(String::from_utf8_lossy(&run.stdout), want);
}

#[cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]
mod built_program {
    use super::*;

    fn program(paths: &[PathBuf], tree: &Path) -> String {
        let mut body = String::new();
        for (i, path) in paths.iter().enumerate() {
            body.push_str(&format!(
                "    let p{i}: i64 = string_addr(cpath(\"{}\"));\n\
                 \x20   let s{i}: i64 = fs_stat(p{i});\n\
                 \x20   print(exists(p{i}));\n\
                 \x20   print(is_dir(p{i}));\n\
                 \x20   print(is_file(p{i}));\n\
                 \x20   print(filestat_size(s{i}));\n\
                 \x20   print(filestat_mode(s{i}));\n\
                 \x20   print(filestat_mtime(s{i}));\n",
                path.display()
            ));
        }
        let log = tree.with_file_name("log").display().to_string();
        body.push_str(&format!(
            "    let w: i64 = string_addr(cpath(\"{log}\"));\n\
             \x20   let t: String = \"abc\";\n\
             \x20   print(write_string(w, string_addr(t), 3));\n\
             \x20   print(write_string(w, string_addr(t), 2));\n\
             \x20   print(append_string(w, string_addr(t), 3));\n\
             \x20   let v: i64 = read_dir(string_addr(cpath(\"{}\")));\n\
             \x20   print(dir_vec_len(v));\n\
             \x20   let e: i64 = dir_vec_get(v, 0);\n\
             \x20   print(direntry_is_dir(e) * 10 + direntry_is_file(e));\n\
             \x20   print(direntry_name_len(e));\n",
            tree.join("inner").display()
        ));
        format!(
            "import std.fs;\nimport std.string;\n\n\
             fn cpath(text: String) -> String {{\n\
             \x20   return string_push_byte(string_push_str(string_new(), text), 0);\n}}\n\n\
             fn main() -> i64 {{\n{body}\
             \x20   print(remove_recursive(string_addr(cpath(\"{}\"))));\n\
             \x20   return 0;\n}}\n",
            tree.display()
        )
    }

    fn want_lines(paths: &[PathBuf]) -> String {
        let mut out = String::new();
        for path in paths {
            let [found, size, mode, mtime] = platform_row(std::fs::metadata(path));
            let meta = std::fs::metadata(path);
            let dir = i64::from(meta.as_ref().is_ok_and(|m| m.is_dir()));
            let file = i64::from(meta.as_ref().is_ok_and(|m| m.is_file()));
            for v in [found, dir, file, size, mode, mtime] {
                out.push_str(&format!("{v}\n"));
            }
        }
        out
    }

    #[test]
    fn a_built_program_agrees_with_the_platform() {
        let dir = common::scratch_dir("std_fs_kind_run");
        let paths = table(&dir);
        // A tree to remove that holds a link to a directory outside of it.
        let tree = dir.join("tree");
        let kept = dir.join("kept");
        std::fs::create_dir_all(tree.join("inner")).expect("tree");
        std::fs::create_dir_all(&kept).expect("kept");
        std::fs::write(tree.join("inner/a"), b"a").expect("a");
        std::fs::write(kept.join("b"), b"b").expect("b");
        std::os::unix::fs::symlink(&kept, tree.join("out")).expect("link out");
        std::fs::write(
            dir.join("Mind.toml"),
            "[package]\nname = \"fk\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"fk\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\n",
        )
        .expect("write Mind.toml");
        std::fs::write(dir.join("main.mind"), program(&paths, &tree)).expect("write main.mind");
        let out = Command::new(common::mindc_bin())
            .args(["build", "--backend", "mlir"])
            .current_dir(&dir)
            .output()
            .expect("run mindc build");
        if !common::gate::compiled("std_fs_kind_run", &out) {
            return;
        }
        // Three writes, then the one entry of `inner` (a file, name of 1 byte).
        let want = want_lines(&paths) + "1\n1\n1\n1\n1\n1\n1\n";
        let run = Command::new(dir.join("target").join("debug").join("fk"))
            .output()
            .expect("run the built executable");
        assert_eq!(run.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&run.stdout), want);
        assert_eq!(std::fs::read(dir.join("log")).expect("log"), b"ababc");
        assert!(!tree.exists(), "the tree is removed");
        assert!(kept.join("b").exists(), "a link is removed, not its target");
    }
}
