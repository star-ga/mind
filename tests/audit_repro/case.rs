// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Shared scaffolding of the audit reproducer tests (`audit_repro_profiles.rs` and
//! `audit_repro_manifest_keys.rs`), included with `#[path]` by each. Each target uses part of it.
//! A case folder belongs to its test: the guard removes it on drop, also when the test panics.
//! `MIND_AUDIT_KEEP_CASES=1` keeps them (the positive control of the leak test).
#![allow(dead_code)]

use super::common;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const NO_BACKEND: &str = "built without the `mlir-build` feature";

pub fn mindc() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mindc"))
}

/// A scratch folder (`mind-audit_repro_<stem>-<pid>` under the per-process scratch root).
pub struct Case(PathBuf);

impl std::ops::Deref for Case {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Case {
    fn drop(&mut self) {
        if std::env::var_os("MIND_AUDIT_KEEP_CASES").is_none() {
            let _ = std::fs::remove_dir_all(&self.0); // a failure shows in the leak test
        }
    }
}

pub fn case_dir(stem: &str) -> Case {
    Case(common::scratch_dir(&format!("audit_repro_{stem}")))
}

pub fn manifest(entry: &str, extra_build: &str) -> String {
    format!(
        "[package]\nname = \"repro\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"{entry}\"\n\
         backend = \"mlir\"\n{extra_build}"
    )
}

/// `mindc build --no-cache --out t` in `dir`: the exit code and the stderr text.
pub fn build_in(dir: &Path) -> (i32, String) {
    let out = mindc()
        .args(["build", "--no-cache", "--out", "t"])
        .current_dir(dir)
        .output()
        .expect("spawn build");
    let code = out.status.code().unwrap_or(-1);
    (code, String::from_utf8_lossy(&out.stderr).into_owned())
}

/// A project (`Mind.toml` plus files, paths relative to its root), built once.
pub fn build_project(stem: &str, manifest: &str, files: &[(&str, &str)]) -> (Case, i32, String) {
    let dir = case_dir(stem);
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    for (name, body) in files {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().expect("parent")).expect("create dir");
        std::fs::write(path, body).expect("write fixture");
    }
    let (code, stderr) = build_in(&dir);
    (dir, code, stderr)
}

#[cfg(feature = "mlir-build")]
pub fn mlir_tools_missing() -> bool {
    libmind::eval::resolve_mlir_build_tools().is_err()
}

#[cfg(not(feature = "mlir-build"))]
pub fn mlir_tools_missing() -> bool {
    false
}

/// What the control of a refusal test shows, and it shows none of the refusal under test. With the
/// MLIR back end and its tools it builds and leaves the artifact. Without the feature it stops at
/// the link with E5003 and names the missing feature. With the feature but no `mlir-opt` on this
/// host it stops with E5004, which names the tool (the third twin row); under `MIND_BENCH_REQUIRE`
/// that row is a FAILURE, because a required exec tier must run the control, not skip it.
pub fn assert_control(dir: &Path, code: i32, stderr: &str, refusal_text: &str, what: &str) {
    assert!(!stderr.contains(refusal_text), "control {what}: {stderr}");
    if cfg!(feature = "mlir-build") && !mlir_tools_missing() {
        assert_eq!(code, 0, "control {what} must build: {stderr}");
        assert!(
            dir.join("t").exists(),
            "control {what}: the artifact must exist"
        );
    } else if cfg!(feature = "mlir-build") {
        assert!(
            !common::gate::enforce_real_backend(),
            "control {what}: E5004 under MIND_BENCH_REQUIRE is a failure (no MLIR tools): {stderr}"
        );
        assert_eq!(code, 1, "control {what}: {stderr}");
        assert!(
            stderr.contains("E5004"),
            "control {what} must name the tool: {stderr}"
        );
    } else {
        assert_eq!(code, 1, "control {what}: {stderr}");
        assert!(
            stderr.contains("E5003") && stderr.contains(NO_BACKEND),
            "control {what} must name the missing feature: {stderr}"
        );
    }
}

/// Build `src` as a bounded native image in `dir` (the committed bounded seed) and run it, under an
/// address-space limit in KiB when one is given: the exit status and the stderr text of the image.
pub fn bounded_image(
    dir: &Path,
    name: &str,
    src: &str,
    limit_kib: Option<u64>,
) -> (Option<i32>, String) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let file = dir.join(format!("{name}.mind"));
    std::fs::write(&file, src).expect("write source");
    let out = dir.join(name);
    let build = mindc()
        .args([
            "build",
            "--backend",
            "native",
            "--native-profile",
            "bounded",
            "--out",
        ])
        .arg(&out)
        .arg(&file)
        .env("MINDC_STD_DIR", repo.join("std"))
        .env(
            "MINDC_NATIVE_ELF",
            repo.join("examples/mindc_mind/testdata/selfhost_loop_bounded/stage1.elf"),
        )
        .output()
        .expect("run bounded build");
    assert_eq!(
        build.status.code(),
        Some(0),
        "{}",
        String::from_utf8_lossy(&build.stderr)
    );
    let limit = limit_kib.map_or(String::new(), |k| format!("ulimit -v {k} && "));
    let run = Command::new("sh")
        .arg("-c")
        .arg(format!("{limit}exec \"$0\""))
        .arg(&out)
        .output();
    let o = run.expect("run image");
    (
        o.status.code(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}
