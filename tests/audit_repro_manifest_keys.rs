// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Reproducer 09 of a downstream audit: `[build] native-profile = "bounded"` was accepted and
//! ignored, so a build that asked for the memory profile got the default image. An unknown `[build]`
//! key is now a warning (the build is the build with no such key), and the two spellings of the
//! memory profile are refused by name. No feature gate: the manifest load runs in every CI profile.
//! A control that must BUILD needs the MLIR back end; `assert_control` tells the twin rows apart.

#[path = "audit_repro/case.rs"]
mod case;
mod common;

use case::{Case, assert_control, build_project, case_dir, manifest, mindc};
use std::path::Path;
use std::process::Command;

const SRC: (&str, &str) = ("src/main.mind", "fn main() -> i64 {\n    0\n}\n");
const VALID: &str = "entry, output, optimization, target, emit, optimize, backend";

fn warning(key: &str) -> String {
    format!(
        "warning[build]: unknown key `{key}` in [build] of Mind.toml is ignored (valid keys: {VALID})"
    )
}

/// One `mindc build --no-cache --out t`: status, stdout, stderr and the artifact bytes (if any).
fn run(dir: &Path) -> (i32, String, String, Option<Vec<u8>>) {
    let out = mindc()
        .args(["build", "--no-cache", "--out", "t"])
        .current_dir(dir)
        .output()
        .expect("spawn build");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
        std::fs::read(dir.join("t")).ok(),
    )
}

fn warnings_of(stderr: &str) -> Vec<&str> {
    stderr
        .lines()
        .filter(|l| l.starts_with("warning[build]"))
        .collect()
}

/// An unknown key warns, one line for each key in sorted order (the keys are written unsorted,
/// and a hash map holds them), once for the run although one build loads the manifest several
/// times. Status, stdout and artifact bytes equal the build with no such key.
#[test]
fn unknown_build_keys_warn_in_sorted_order_and_change_nothing() {
    let keys = ["strip", "lto", "protection-level", "protection", "release"];
    let extra: String = keys.iter().map(|k| format!("{k} = \"x\"\n")).collect();
    let dir = case_dir("repro09a");
    std::fs::create_dir_all(dir.join("src")).expect("create src");
    std::fs::write(dir.join(SRC.0), SRC.1).expect("write source");
    std::fs::write(dir.join("Mind.toml"), manifest("src/main.mind", &extra)).expect("manifest");
    let (code, stdout, stderr, artifact) = run(&dir);
    let mut sorted = keys;
    sorted.sort(); // the keys, not their lines: "protection" sorts before "protection-level"
    let want: Vec<String> = sorted.iter().map(|k| warning(k)).collect();
    assert_eq!(warnings_of(&stderr), want, "{stderr}");
    std::fs::remove_file(dir.join("t")).ok();
    std::fs::write(dir.join("Mind.toml"), manifest("src/main.mind", "")).expect("manifest");
    let (code0, stdout0, stderr0, artifact0) = run(&dir);
    assert_control(&dir, code0, &stderr0, "unknown key", "09a");
    assert_eq!(
        code, code0,
        "status must equal the build with no key: {stderr}"
    );
    assert_eq!(stdout, stdout0, "stdout must equal the build with no key");
    assert_eq!(
        artifact, artifact0,
        "artifact bytes must equal the build with no key"
    );
}

/// Each spelling of the memory profile is refused by name with the flag, no artifact, and the
/// status of any other manifest load error (a key of the wrong type is the control).
#[test]
fn the_profile_spellings_are_refused_by_name_with_the_flag() {
    let (bad, bad_code, _) = build_project(
        "repro09bad",
        &manifest("src/main.mind", "emit = 7\n"),
        &[SRC],
    );
    assert_ne!(bad_code, 0, "control: a bad manifest fails to load");
    drop(bad);
    for key in ["native-profile", "native_profile"] {
        let extra = format!("{key} = \"bounded\"\n");
        let (dir, code, stderr) =
            build_project("repro09b", &manifest("src/main.mind", &extra), &[SRC]);
        let want = format!(
            "error[build]: manifest error: `{key}` is not a [build] key: only the flag `--native-profile bounded` \
             selects the native profile (valid keys: {VALID})"
        );
        assert!(stderr.contains(&want), "{key}: {stderr}");
        assert_eq!(code, bad_code, "{key}: the status of a manifest load error");
        assert!(!dir.join("t").exists(), "{key}: no artifact");
        assert!(
            warnings_of(&stderr).is_empty(),
            "{key}: refused, not warned: {stderr}"
        );
    }
    // A near spelling is only unknown: one warning, no refusal.
    let (_dir, _, stderr) = build_project(
        "repro09near",
        &manifest("src/main.mind", "native-profiles = 1\n"),
        &[SRC],
    );
    assert_eq!(
        warnings_of(&stderr),
        [warning("native-profiles")],
        "{stderr}"
    );
    assert!(!stderr.contains("is not a [build] key"), "{stderr}");
}

/// The seven valid keys together give no warning and build as before.
#[test]
fn the_seven_valid_build_keys_give_no_warning() {
    let manifest = "[package]\nname = \"repro\"\nversion = \"0.1.0\"\n\n[build]\n\
        entry = \"src/main.mind\"\noutput = \"t\"\noptimization = \"aggressive\"\n\
        target = \"cpu\"\nemit = \"binary\"\noptimize = \"debug\"\nbackend = \"mlir\"\n";
    let (dir, code, stderr) = build_project("repro09c", manifest, &[SRC]);
    assert!(warnings_of(&stderr).is_empty(), "{stderr}");
    assert_control(&dir, code, &stderr, "unknown key", "09c");
}

/// Each case folder is removed with its test, also when the test fails. The refusal test above runs
/// as a child with `--test-threads=1`; its folders carry the child's pid. With
/// `MIND_AUDIT_KEEP_CASES=1` they stay (the positive control: the child does make folders), and
/// without it none is left.
#[test]
fn no_case_folder_outlives_its_test() {
    let probe: Case = case_dir("leakprobe");
    let root = probe.parent().expect("scratch root").to_path_buf();
    let exe = std::env::current_exe().expect("test exe");
    let leftovers = |keep: bool| {
        let mut cmd = Command::new(&exe);
        cmd.args([
            "--exact",
            "the_profile_spellings_are_refused_by_name_with_the_flag",
            "--test-threads=1",
        ])
        .env_remove("MIND_AUDIT_KEEP_CASES")
        .stdout(std::process::Stdio::piped());
        if keep {
            cmd.env("MIND_AUDIT_KEEP_CASES", "1");
        }
        let child = cmd.spawn().expect("spawn child");
        let tail = format!("-{}", child.id());
        let out = child.wait_with_output().expect("wait child");
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "the child test must run: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let left: Vec<_> = std::fs::read_dir(&root)
            .expect("read scratch root")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                n.starts_with("mind-audit_repro_") && n.ends_with(&tail)
            })
            .collect();
        for p in &left {
            std::fs::remove_dir_all(p).ok();
        }
        left.len()
    };
    assert!(
        leftovers(true) >= 2,
        "control: the kept child leaves its folders"
    );
    assert_eq!(leftovers(false), 0, "a finished test leaves no case folder");
}
