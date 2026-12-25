// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A project that calls an `f64` function of `std.detmath` builds, also as the shared library
//! that a project gives without `--emit`.
//!
//! Mutant that turns this red: the typed result of a std call read as `i64` (the library
//! stops in `mlir-opt` with `'i64' vs 'f64'`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test detmath_project_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

use common::{require_mindc, scratch_dir};

const SRC: &str = "import std.detmath;\n\n\
    fn main() -> i64 {\n\
    let r: f64 = log(1.0);\n\
    if r > 0.0 - 0.000001 && r < 0.000001 { return 42; }\n\
    return 1;\n}\n";

#[test]
fn a_project_with_detmath_builds() {
    let dir = scratch_dir("detmath_project");
    std::fs::create_dir_all(dir.join("src")).expect("source folder");
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
        [build]\nentry = \"src/main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    std::fs::write(dir.join("src/main.mind"), SRC).expect("write source");

    for emit in [None, Some("binary")] {
        let mut args = vec!["build".to_string(), "--backend=mlir".to_string()];
        if let Some(kind) = emit {
            args.push(format!("--emit={kind}"));
            args.push("--out=x".to_string());
        }
        let out = Command::new(require_mindc())
            .args(&args)
            .current_dir(&dir)
            .output()
            .expect("spawn mindc");
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        // A library that fails to link is reported with status 0, so read the text too.
        assert!(
            out.status.success() && !text.contains("error"),
            "{emit:?}: {text}"
        );
    }
    let status = Command::new(dir.join("x")).status().expect("run the image");
    assert_eq!(status.code(), Some(42));
}
