// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Guards for the pure-move splits of three over-long test files and for two
//! public-text rules of the 0.10.5 close-out.
//!
//! They live apart from `module_size_ratchet.rs`: that file is already over
//! 400 lines, and a file over 400 lines does not grow in a close-out change.
//!
//! * Every part of a split family is tracked and has 1 to 400 lines.
//! * No tracked Rust source, and neither `examples/mindc_mind/PARTS.md` nor its
//!   companion `PARTS_FRONT.md`, names the internal row id of the raw_memory
//!   capability mark. The needle is built from two parts, so this file does not
//!   name it either, and the scan does not skip this file.
//! * `decode.rs` ends its module doc at the RFC citation, with no
//!   written-byte claim.

use std::path::PathBuf;
use std::process::Command;

const SPLIT_PART_CEILING: usize = 400;

/// Each family is the root file and its parts.
const SPLIT_FAMILIES: &[&[&str]] = &[
    &[
        "src/ir/compact/v2/evidence_tests.rs",
        "src/ir/compact/v2/evidence_tests/chain_verify.rs",
        "src/ir/compact/v2/evidence_tests/shape.rs",
    ],
    &[
        "tests/runtime_growth_buffer_run.rs",
        "tests/runtime_growth_buffer_run/strings.rs",
    ],
    &[
        "tests/verify_byte_sweep.rs",
        "tests/verify_byte_sweep/build_run.rs",
        "tests/verify_byte_sweep/gate.rs",
    ],
];

fn manifest_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Tracked Rust files under `src/` and `tests/`, read off the index.
fn tracked_rust() -> Vec<String> {
    let out = Command::new("git")
        .current_dir(manifest_root())
        .args(["ls-files", "-z", "--", "src", "tests"])
        .output()
        .expect("`git ls-files` must run from a checkout");
    assert!(
        out.status.success(),
        "`git ls-files` failed ({}): {}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    let mut files: Vec<String> = String::from_utf8(out.stdout)
        .expect("git emits utf-8 paths")
        .split('\0')
        .filter(|p| p.ends_with(".rs"))
        .map(str::to_string)
        .collect();
    files.sort();
    files
}

fn read_tracked(path: &str) -> String {
    std::fs::read_to_string(manifest_root().join(path)).unwrap_or_else(|e| panic!("{path}: {e}"))
}

#[test]
fn split_families_keep_every_part_at_most_400_lines() {
    let tracked = tracked_rust();
    for family in SPLIT_FAMILIES {
        assert!(
            family.len() > 1,
            "a family of one file is no split: {family:?}"
        );
        for path in *family {
            assert!(
                tracked.iter().any(|p| p == path),
                "{path} is not a tracked source file: part missing"
            );
            let lines = read_tracked(path).lines().count();
            assert!(
                (1..=SPLIT_PART_CEILING).contains(&lines),
                "{path} has {lines} lines; a part of a split family has 1 to {SPLIT_PART_CEILING}"
            );
        }
    }
}

#[test]
fn public_comments_name_no_internal_row_and_decode_doc_has_no_written_byte_claim() {
    // The positive control is the count of files read: a scan of nothing proves nothing.
    let rust = tracked_rust();
    assert!(
        rust.len() > 100,
        "the scan read only {} Rust files",
        rust.len()
    );
    // Built from two parts: this file must not hold the id it forbids.
    let needle = ["DN", "14"].join("-");
    let named: Vec<&String> = rust
        .iter()
        .filter(|p| read_tracked(p).contains(&needle))
        .collect();
    assert!(
        named.is_empty(),
        "an internal row id is in public comments: {named:?}"
    );
    let signature = read_tracked("src/ir/native_lane_profile/signature.rs");
    assert!(signature.contains("`#[raw_memory]` is the raw_memory capability mark"));
    let front = read_tracked("examples/mindc_mind/PARTS_FRONT.md");
    let parts = read_tracked("examples/mindc_mind/PARTS.md");
    assert!(
        !front.contains(&needle) && !parts.contains(&needle),
        "PARTS.md or PARTS_FRONT.md names an internal row id"
    );
    assert!(parts.contains("the raw_memory capability mark"));
    // decode.rs: the module doc ends at the RFC citation, with no written-byte claim.
    let decode = read_tracked("src/ir/compact/v3/evidence/decode.rs");
    let line6 = decode.lines().nth(5).expect("decode.rs has a line 6");
    assert_eq!(line6, "//! refuses the rest (RFC 0016 §3.3).");
    assert!(!decode.contains("no written byte changes"));
}
