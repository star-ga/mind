// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.posix` `fdopendir` tells a directory from every other file by the answer of the kernel,
//! and the listing behind it starts at the first entry.
//!
//! Gate: `cargo test --features "mlir-build std-surface cross-module-imports"
//!                   --test std_posix_fdopendir_run`

#![cfg(all(
    target_os = "linux",
    target_arch = "x86_64",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

/// For each path: `fdopendir` of it as 1 or the error, and the number of its entries.
const PROGRAM: &str = r#"import std.posix;
import std.string;

fn listed(path: String) -> i64 {
    let fd: i64 = posix.open(string_addr(string_push_byte(path, 0)), 0, 0);
    let d: i64 = posix.fdopendir(fd);
    if d < 0 {
        return d;
    }
    let mut n: i64 = 0;
    while posix.readdir(d) > 0 {
        n = n + 1;
    }
    if posix.closedir(d) != 0 {
        return 0 - 1000;
    }
    n
}

fn main() -> i64 {
"#;

#[test]
fn a_directory_is_listed_from_its_start_and_another_file_is_refused() {
    let dir = common::scratch_dir("std_posix_fdopendir_run");
    let many = dir.join("many");
    let none = dir.join("none");
    std::fs::create_dir_all(&many).expect("many");
    std::fs::create_dir_all(&none).expect("none");
    for i in 0..300 {
        std::fs::write(many.join(format!("entry_with_a_long_name_{i}")), b"").expect("entry");
    }
    let file = many.join("entry_with_a_long_name_0");
    let link = dir.join("link");
    let _ = std::fs::remove_file(&link);
    std::os::unix::fs::symlink(&many, &link).expect("link");
    let absent = dir.join("absent");
    // `.` and `..` are entries too.
    let rows = [
        (many.as_path(), 302),
        (none.as_path(), 2),
        (link.as_path(), 302),
        (file.as_path(), -20),
        (std::path::Path::new("/dev/null"), -20),
        (absent.as_path(), -9),
    ];
    let prints: String = rows
        .iter()
        .map(|(path, _)| {
            let path = path.display();
            format!("    print(listed(string_push_str(string_new(), \"{path}\")));\n")
        })
        .collect();
    let source = format!("{PROGRAM}{prints}    return 0;\n}}\n");
    std::fs::write(dir.join("main.mind"), source).expect("main.mind");
    let manifest =
        "[package]\nname = \"fd\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("Mind.toml");
    let exe = dir.join("fd.bin");
    let out = Command::new(common::require_mindc())
        .args(["build", "--backend", "mlir", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("run mindc build");
    if !common::gate::compiled("std_posix_fdopendir_run", &out) {
        return;
    }
    let run = Command::new(&exe).output().expect("run the program");
    let want: String = rows.iter().map(|(_, want)| format!("{want}\n")).collect();
    assert_eq!(String::from_utf8_lossy(&run.stdout), want, "{run:?}");
}
