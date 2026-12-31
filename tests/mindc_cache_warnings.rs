// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build that gave a warning about the program gives it again each time, also when the later
//! build of the same sources comes out of the cache. A build with no warning is cached too.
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

/// The type check warns `infinite_float` here.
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
fn a_build_that_warned_warns_again_out_of_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    make_project(tmp.path(), WARNS);
    let mindc = require_mindc();
    let first = run_build_captured(&mindc, tmp.path(), &["--out", "first"]);
    if !common::gate::compiled("mindc_cache_warnings", &first) {
        return;
    }
    assert!(said(&first).contains("infinite_float"), "{}", said(&first));
    let warning = |output: &Output| {
        let said = said(output);
        let from = said.find("warning[").expect("a warning");
        said[from..].to_string()
    };
    let bytes = |name: &str| fs::read(tmp.path().join(name)).unwrap();
    for name in ["second", "third"] {
        let next = run_build_captured(&mindc, tmp.path(), &["--out", name]);
        assert!(next.status.success(), "{}", said(&next));
        assert!(said(&next).contains("[CACHE HIT]"), "{}", said(&next));
        assert_eq!(warning(&next), warning(&first));
        assert_eq!(bytes(name), bytes("first"));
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
