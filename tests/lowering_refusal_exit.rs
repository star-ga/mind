// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A lowering refusal on the single-file path ends with a coded diagnostic and
//! status 1, never with a Rust panic (status 101). Each input passes the type
//! check and is then refused by a fail-closed guard in lowering.

// The programs here import std modules and lower array values: the std-surface build only.
#![cfg(feature = "std-surface")]

use std::process::Command;

const CASES: &[(&str, &str)] = &[
    (
        "tuple-index",
        "fn main() {\n    let x: f64 = 1.2.3;\n    return 0;\n}\n",
    ),
    (
        "slice-range",
        "fn main() -> i64 {\n    let a: [i64; 4] = [1, 2, 3, 4];\n    return a[1..3][0];\n}\n",
    ),
    (
        "match-arm",
        "fn main() -> i64 {\n    let p = (1, 2);\n    let y = match p {J        (a, b) => a + b,\n    };\n    return y;\n}\n",
    ),
    ("undefined-ident", "fn f() {0    return;\n}\n\nf"),
    (
        "index-assign",
        "struct S { xs: [u8; 1] }\nfn f(s: S) -> i64 {\n    s.xr[0] = \"x\";\n    return 0;\n}\nfn main() -> i64 {\n    return 0;\n}\n",
    ),
    (
        "method",
        "fn main() -> i64 {\n    let o: Option<i64> = None;\n    return o._or(7);\n}\n",
    ),
];

#[test]
fn single_file_lowering_refusal_is_a_coded_error_not_a_panic() {
    let mut failures = Vec::new();
    for (name, src) in CASES {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join("f.mind"), src).expect("write f.mind");
        let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
            .args(["f.mind", "--emit-ir"])
            .current_dir(dir.path())
            .output()
            .expect("spawn mindc");
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        let rc = out.status.code();
        if rc != Some(1) || err.contains("panicked") || !err.contains("error[") {
            failures.push(format!("{name}: rc {rc:?}: {err}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n---\n"));
}

/// `mindc check std/ examples/` is a blocking CI step, so a shipped example
/// must pass `check`.
#[test]
fn the_cnn_example_passes_check() {
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["check", "examples/cnn_classifier.mind"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("spawn mindc");
    let text =
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{text}");
}
