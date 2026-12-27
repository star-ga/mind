// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each allocation of a map fails one time: the program ends with the status 70, touches nothing
//! behind the end of a block and nothing that is free, and the map is as it was before the call.
//!
//! The maps and their checks are MIND (`map_alloc_fail_run/legs.mind`). The allocator behind the
//! program is C (`allocator.c`): it fails call number k and puts a closed page behind each block.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_alloc_fail_run`

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

/// The leg, the pairs of the map before the call, and the number of allocations of the call.
const LEGS: &[(&str, i64, i64)] = &[
    ("new", 0, 1),
    // The block of the first pair, and of each growth; from 16 places on it holds the index.
    ("words", 0, 1),
    ("words", 3, 0),
    ("words", 4, 1),
    ("words", 8, 1),
    ("words", 16, 1),
    ("words", 64, 1),
    // The copy of the key, alone and behind a growth.
    ("texts", 0, 2),
    ("texts", 3, 1),
    ("texts", 4, 2),
    ("texts", 8, 2),
    ("texts", 16, 2),
    ("texts", 20, 1),
    // The first growth of a record that a program filled copies each key, and the new one.
    ("filled", 5, 7),
    ("filled", 20, 22),
    // The record, its words, and a new copy of the key that the program changed.
    ("keys", 5, 3),
    ("keys", 20, 3),
    ("values", 5, 2),
    // The new record, then a block for 1, 5, 9 (and 17) elements and a copy of each element.
    ("union", 2, 6),
    ("union", 7, 13),
    ("union", 15, 22),
];

fn build(dir: &Path) -> PathBuf {
    let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/map_alloc_fail_run");
    let (source, object, exe) = (dir.join("legs.mind"), dir.join("legs.o"), dir.join("legs"));
    std::fs::copy(from.join("legs.mind"), &source).expect("copy the program");
    let out = Command::new(common::mindc_bin())
        .arg("build")
        .arg(&source)
        .args(["--backend", "mlir", "--emit", "object", "--out"])
        .arg(&object)
        .current_dir(dir)
        .output()
        .expect("run mindc");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let wrapped = [
        "malloc",
        "calloc",
        "realloc",
        "free",
        "malloc_usable_size",
        "_Exit",
    ];
    let out = Command::new("cc")
        .args(["-O1", "-fno-builtin", "-o"])
        .arg(&exe)
        .arg(from.join("allocator.c"))
        .arg(&object)
        .args(wrapped.map(|name| format!("-Wl,--wrap={name}")))
        .args(["-lm", "-lpthread", "-ldl"])
        .output()
        .expect("run cc");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    exe
}

#[test]
fn a_failed_allocation_stops_the_program_and_leaves_the_map_whole() {
    let dir = tempfile::tempdir().expect("tempdir");
    let exe = build(dir.path());
    let mut wrong = Vec::new();
    for &(leg, pairs, calls) in LEGS {
        // One more call than there are: the program ends right, so the number is exact.
        for k in 0..=calls {
            let want = if k < calls { 70 } else { 0 };
            let out = Command::new(&exe)
                .args([leg, &pairs.to_string(), &k.to_string()])
                .output()
                .expect("run the program");
            if out.status.code() != Some(want) {
                wrong.push(format!(
                    "{leg} {pairs} k={k}: want {want}, {:?}",
                    out.status
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
