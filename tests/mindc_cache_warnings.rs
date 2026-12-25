// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build that gave a warning about the program writes no cache object: each later build of the
//! same sources compiles again and gives the warning again. A build with no warning is cached.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test mindc_cache_warnings`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::fs;
use std::path::Path;
use std::process::Output;

use common::{require_mindc, run_build_captured};

/// The type check warns `infinite_float` here, after the cache was read.
const WARNS: &str = "fn main() -> i64 {
    let big: f64 = 1.5e400;
    if big > 1e308 {
        return 7;
    }
    return 0;
}
";

const QUIET: &str = "fn main() -> i64 {
    return 7;
}
";

fn make_project(dir: &Path, source: &str) {
    fs::create_dir_all(dir.join("src")).unwrap();
    let toml =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    fs::write(dir.join("Mind.toml"), toml).unwrap();
    fs::write(dir.join("src/main.mind"), source).unwrap();
}

fn said(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn a_build_that_warned_is_not_served_from_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    make_project(tmp.path(), WARNS);
    let mindc = require_mindc();
    let first = run_build_captured(&mindc, tmp.path(), &[]);
    if !common::gate::compiled("mindc_cache_warnings", &first) {
        return;
    }
    assert!(said(&first).contains("infinite_float"), "{}", said(&first));
    for _ in 0..2 {
        let next = run_build_captured(&mindc, tmp.path(), &[]);
        assert!(next.status.success(), "{}", said(&next));
        assert!(said(&next).contains("infinite_float"), "{}", said(&next));
        assert!(!said(&next).contains("[CACHE HIT]"), "{}", said(&next));
    }
}

#[test]
fn a_build_with_no_warning_is_served_from_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    make_project(tmp.path(), QUIET);
    let mindc = require_mindc();
    let first = run_build_captured(&mindc, tmp.path(), &["--out", "first"]);
    if !common::gate::compiled("mindc_cache_warnings", &first) {
        return;
    }
    let second = run_build_captured(&mindc, tmp.path(), &["--out", "second"]);
    assert!(second.status.success(), "{}", said(&second));
    assert!(said(&second).contains("[CACHE HIT]"), "{}", said(&second));
    let bytes = |name: &str| fs::read(tmp.path().join(name)).unwrap();
    assert_eq!(bytes("first"), bytes("second"));
}
