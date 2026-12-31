// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std` text formats at RUN time: each program in `tests/std_format/` prints
//! what its `.out` file holds, on the MLIR back end, and on the native back end
//! when the native back end takes the program. A program with `import
//! std.string` runs the C runtime's twin of that module, so some programs also
//! run against the MIND bodies under other names. It ends with status 0, or with
//! the status that its `.exit` file holds.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

use std::path::Path;
use std::process::Command;

fn judge(source: &Path, backend: &str) -> Option<String> {
    let dir = tempfile::tempdir().expect("tempdir");
    let entry = dir.path().join("p.mind");
    std::fs::copy(source, &entry).expect("copy");
    let exe = dir.path().join("p.bin");
    let build = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["build", "p.mind", "--backend", backend, "--out"])
        .arg(&exe)
        .current_dir(dir.path())
        .output()
        .expect("mindc");
    if !build.status.success() {
        let text = String::from_utf8_lossy(&build.stderr).into_owned();
        // The native back end may refuse a form it does not have yet. A stale std
        // seed is not such a form.
        let lane = backend == "native" && text.contains("error[") && !text.contains("seed blob");
        return (!lane).then(|| format!("build failed: {text}"));
    }
    let run = Command::new(&exe).output().expect("run");
    let got = String::from_utf8_lossy(&run.stdout).into_owned();
    let want = std::fs::read_to_string(source.with_extension("out")).expect(".out");
    let code = std::fs::read_to_string(source.with_extension("exit"))
        .map_or(0, |t| t.trim().parse().expect(".exit"));
    (run.status.code() != Some(code) || got != want).then(|| format!("{} got {got:?}", run.status))
}

#[test]
fn each_format_program_prints_its_answer() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/std_format");
    let mut programs: Vec<_> = std::fs::read_dir(root)
        .expect("tests/std_format")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "mind"))
        .collect();
    programs.sort();
    assert!(programs.len() >= 12, "programs missing: {}", programs.len());
    let mut faults = Vec::new();
    for source in &programs {
        for backend in ["mlir", "native"] {
            if let Some(why) = judge(source, backend) {
                faults.push(format!("{} {backend}: {why}", source.display()));
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn the_mind_bodies_of_std_string_answer_as_the_runtime_does() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let body = std::fs::read_to_string(root.join("std/string.mind")).expect("std.string");
    for name in ["utf8_pairs", "utf8_ends", "string_min"] {
        let source = root.join("tests/std_format").join(name);
        let program = std::fs::read_to_string(source.with_extension("mind")).expect("program");
        let joined = format!("{body}\n{}", program.replace("import std.string;", ""));
        let dir = tempfile::tempdir().expect("tempdir");
        let renamed = dir.path().join("body.mind");
        let own = joined.replace("string_", "body_string_");
        let own = own.replace("import std.body_string_", "import std.string_");
        std::fs::write(&renamed, own).expect("write");
        std::fs::copy(source.with_extension("out"), renamed.with_extension("out")).expect("out");
        assert_eq!(judge(&renamed, "mlir"), None, "{name}");
    }
}
