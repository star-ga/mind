// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One build of `can_build()` answers all threads of a test program.
//!
//! The test writes a shell script as its `mlir-opt`, so this file is built on unix only.

#![cfg(unix)]

use crate::common::project_parity::can_build;

#[cfg(target_os = "linux")]
const LOG: &str = "MIND_TEST_CAN_BUILD_LOG";

/// Several tests ask `can_build()` at the same time, and each build of it writes the same folder: one build must answer all.
/// A second process asks first, from four threads. Its `mlir-opt` writes down which build calls it and holds the first one
/// until another begins, or for 2 s. So without the one answer the builds always overlap, and there are four of them.
#[cfg(target_os = "linux")]
#[test]
fn can_build_builds_once_for_all_threads() {
    if std::env::var_os(LOG).is_some() {
        std::thread::scope(|s| {
            let all: Vec<_> = (0..4).map(|_| s.spawn(can_build)).collect();
            assert!(all.into_iter().all(|t| t.join().expect("can_build")));
        });
    } else if can_build() {
        one_build_for_four_threads();
    }
}

#[cfg(target_os = "linux")]
fn one_build_for_four_threads() {
    use std::os::unix::fs::PermissionsExt;
    let dir = crate::common::scratch_dir("can_build_once");
    let (log, tool) = (dir.join("log"), dir.join("mlir-opt"));
    let real = std::env::var("MLIR_OPT").unwrap_or_else(|_| "mlir-opt".to_string());
    let hold = "for _ in 1 2 3 4 5 6 7 8 9 10; do\n\
                [ \"$(sort -u \"$MIND_TEST_CAN_BUILD_LOG\" | wc -l)\" -gt 1 ] && break\nsleep 0.2\ndone";
    let script = format!("#!/bin/sh\necho $PPID >> \"${LOG}\"\n{hold}\nexec \"{real}\" \"$@\"\n");
    std::fs::write(&tool, script).expect("write the tool");
    std::fs::set_permissions(&tool, PermissionsExt::from_mode(0o755)).expect("chmod");
    let out = std::process::Command::new(std::env::current_exe().expect("test exe"))
        .args([
            "--exact",
            "build_once::can_build_builds_once_for_all_threads",
        ])
        .env(LOG, &log)
        .env("MLIR_OPT", &tool)
        .output()
        .expect("run the test program");
    let text = String::from_utf8_lossy(&out.stdout);
    let calls = std::fs::read_to_string(&log).expect("the tool was called");
    let builds: std::collections::BTreeSet<&str> = calls.lines().collect();
    assert_eq!(builds.len(), 1, "one build for all threads: {text}");
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
}
