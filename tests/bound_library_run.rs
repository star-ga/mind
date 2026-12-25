// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name of an `extern "C" bind("<soname>")` block comes from that library, or the build says it.

#![cfg(all(unix, target_os = "linux", feature = "mlir-build"))]

mod common;

use common::{gate, require_mindc, scratch_dir};
use std::path::PathBuf;
use std::process::{Command, Output};

const ALPHA: &str = "long alpha_tag(void) { return 1; }\nlong version(void) { return 100; }\n";
const BETA: &str = "long version(void) { return 20; }\nlong imaxabs(long x) { return 77; }\n\
                    long beta_tag(void) { return 7; }\n";

/// A project of `source` beside `libalpha.so.1` and `libbeta.so.1`, built with `emit`.
fn build(stem: &str, source: &str, emit: &str) -> (Output, PathBuf) {
    let dir = scratch_dir("bound_library").join(stem);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n",
    );
    put("main.mind", source);
    for (name, text) in [("alpha", ALPHA), ("beta", BETA)] {
        put(&format!("{name}.c"), text);
        let lib = format!("lib{name}.so.1");
        let cc = Command::new("cc")
            .args(["-shared", "-fPIC", "-fno-builtin", "-o", &lib])
            .arg(format!("-Wl,-soname,{lib}"))
            .arg(format!("{name}.c"))
            .current_dir(&dir)
            .status()
            .expect("spawn cc");
        assert!(cc.success(), "{stem}: {lib}");
    }
    let short = dir.join("libbeta.so");
    let _ = std::fs::remove_file(&short);
    std::os::unix::fs::symlink("libbeta.so.1", short).expect("the short name");
    let image = dir.join("p.out");
    let _ = std::fs::remove_file(&image);
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--no-cache", emit])
        .arg(format!("--out={}", image.display()))
        .env("LIBRARY_PATH", &dir)
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    (out, image)
}

fn assert_value(stem: &str, source: &str, expected: i32) {
    assert_says(stem, source, expected, &[]);
}

/// The value of the program, and each needle in the text of its build.
fn assert_says(stem: &str, source: &str, expected: i32, needles: &[&str]) {
    let (out, exe) = build(stem, source, "--emit=binary");
    if !gate::compiled(&format!("bound_library::{stem}"), &out) {
        return;
    }
    let text = String::from_utf8_lossy(&out.stderr);
    for needle in needles {
        assert!(
            text.contains(needle),
            "{stem}: {needle:?} is absent\n{text}"
        );
    }
    let ran = Command::new(&exe)
        .env("LD_LIBRARY_PATH", exe.parent().expect("a folder"))
        .output()
        .expect("run the executable");
    assert_eq!(ran.status.code(), Some(expected), "{stem}");
}

const SHARED_NAME: &str = "extern \"C\" bind(\"libalpha.so.1\") { fn alpha_tag() -> i64; }\n\
                           extern \"C\" bind(\"libbeta.so.1\") { fn version() -> i64; }\n\
                           pub fn main() -> i64 { return alpha_tag() + version(); }\n";

#[test]
fn a_name_that_an_earlier_library_has_is_warned() {
    let needles = [
        "warning[E2045]",
        "`version`",
        "libbeta.so.1",
        "libalpha.so.1",
    ];
    assert_says("earlier_library", SHARED_NAME, 101, &needles);
    let (out, image) = build("earlier_library_so", SHARED_NAME, "--emit=cdylib");
    let text = String::from_utf8_lossy(&out.stderr);
    // A shared library is written as `lib<name>.so`.
    let library = image.with_file_name("libp.out.so");
    assert!(out.status.success() && library.exists(), "{text}");
    for needle in needles {
        assert!(text.contains(needle), "{needle:?} is absent\n{text}");
    }
}

#[test]
fn a_name_that_the_c_runtime_has_too_is_warned() {
    let source = "extern \"C\" bind(\"libbeta.so.1\") { fn imaxabs(x: i64) -> i64; }\n\
                  pub fn main() -> i64 { return imaxabs(0 - 5); }\n";
    let needles = ["warning[E2045]", "`imaxabs`", "libbeta.so.1", "libc.so"];
    assert_says("c_runtime", source, 5, &needles);
}

#[test]
fn one_library_gives_its_own_value() {
    let source = "extern \"C\" bind(\"libbeta.so.1\") { fn version() -> i64; }\n\
                  pub fn main() -> i64 { return version(); }\n";
    assert_value("one_library", source, 20);
}

#[test]
fn one_library_under_two_names_builds() {
    let source = "extern \"C\" bind(\"libbeta.so\") { fn version() -> i64; }\n\
                  extern \"C\" bind(\"libbeta.so.1\") { fn beta_tag() -> i64; }\n\
                  pub fn main() -> i64 { return version() + beta_tag(); }\n";
    assert_value("two_names", source, 27);
}

#[test]
fn libraries_bound_for_names_that_are_their_own_build() {
    // `libbeta` has `version` too, but the program takes it from the library that comes first.
    let source = "extern \"C\" bind(\"libalpha.so.1\") { fn version() -> i64; }\n\
                  extern \"C\" bind(\"libbeta.so.1\") { fn beta_tag() -> i64; }\n\
                  pub fn main() -> i64 { return version() + beta_tag(); }\n";
    assert_value("own_names", source, 107);
}
