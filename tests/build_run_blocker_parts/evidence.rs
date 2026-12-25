// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A refused runnable build writes no evidence file. A submodule of
//! `build_run_runnable_blocker_gate` (a test file above 400 lines does not grow).

use super::BLOCKER_MIND;
use crate::blocker_support::output_text;
use crate::common::mindc_bin;
use std::fs;
use std::process::Command;

/// A refused runnable build (rc 1) writes NO artifact. `--emit-evidence` used
/// to run before the runnable-blocker check, so `--emit-evidence ev --emit-shared
/// so` (and `--emit-obj`) exited 1 yet left `ev` on disk. `--emit-evidence` ALONE
/// stays a success: it is backend-neutral and not a runnable artifact.
#[test]
fn a_refused_runnable_build_writes_no_evidence_file() {
    let mindc = mindc_bin();
    let td = tempfile::tempdir().expect("tempdir");
    let src = td.path().join("blocker.mind");
    fs::write(&src, BLOCKER_MIND).expect("write source");

    // Positive control: evidence alone succeeds and DOES write the file, so the
    // "no file" assertions below cannot pass because nothing is ever produced.
    let alone = td.path().join("alone.mic3");
    let ok = Command::new(&mindc)
        .arg(&src)
        .arg("--emit-evidence")
        .arg(&alone)
        .output()
        .expect("run mindc --emit-evidence");
    assert!(
        ok.status.success() && alone.is_file(),
        "evidence alone must succeed and write its file: {}",
        output_text(&ok)
    );

    for (flag, ext) in [("--emit-shared", "so"), ("--emit-obj", "o")] {
        // Both flag orders: the gate must not depend on argv order.
        for evidence_first in [true, false] {
            let ev = td.path().join(format!("ev{ext}{evidence_first}.mic3"));
            let out = td.path().join(format!("out{evidence_first}.{ext}"));
            let mut cmd = Command::new(&mindc);
            cmd.arg(&src);
            if evidence_first {
                cmd.arg("--emit-evidence").arg(&ev).arg(flag).arg(&out);
            } else {
                cmd.arg(flag).arg(&out).arg("--emit-evidence").arg(&ev);
            }
            let built = cmd.output().expect("run mindc");
            let text = output_text(&built);
            if crate::common::gate::is_capability_gap(&text) {
                crate::common::gate::skipped(
                    "build_run_runnable_blocker_gate",
                    "refused-build evidence: needs mlir-build",
                );
                return;
            }
            assert_eq!(built.status.code(), Some(1), "{flag}: {text}");
            assert!(
                text.contains("enum_match_unsupported_payload"),
                "{flag}: the refusal must name the blocker: {text}"
            );
            assert!(
                !ev.exists(),
                "{flag}: a refused build wrote evidence {ev:?}"
            );
            assert!(!out.exists(), "{flag}: a refused build wrote {out:?}");
        }
    }
}
