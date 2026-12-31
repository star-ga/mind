// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The coverage report of the G2.1 comparison: one line per fixture, the counts, the findings.

use super::{Outcome, repo_root};
use std::{
    fs,
    path::{Path, PathBuf},
};

pub(super) fn write_coverage_report(rows: &[(PathBuf, Outcome)], report_path: &Path) -> String {
    let mut buf = String::new();
    buf.push_str("RFC 0010 G2.1 -- Differential Coverage Report\n");
    buf.push_str("==============================================\n\n");

    let mut n_match = 0usize;
    let mut n_reject_match = 0usize;
    let mut n_known_gap = 0usize;
    let mut n_diverge = 0usize;
    let mut n_crash = 0usize;
    let mut n_unsupported = 0usize;
    let mut n_rust_only = 0usize;

    let root = repo_root();

    for (path, outcome) in rows {
        let rel = path
            .strip_prefix(&root)
            .unwrap_or(path)
            .display()
            .to_string();

        match outcome {
            Outcome::Match => {
                n_match += 1;
                buf.push_str(&format!("MATCH            {rel}\n"));
            }
            Outcome::RejectMatch => {
                n_reject_match += 1;
                buf.push_str(&format!("REJECT_MATCH     {rel}\n"));
            }
            Outcome::KnownGap { .. } => {
                n_known_gap += 1;
                buf.push_str(&format!("KNOWN_GAP        {rel}\n"));
            }
            Outcome::Diverge { diff_preview } => {
                n_diverge += 1;
                buf.push_str(&format!("DIVERGE          {rel}\n"));
                for line in diff_preview.lines() {
                    buf.push_str(&format!("                   {line}\n"));
                }
            }
            Outcome::MindCrash { reason } => {
                n_crash += 1;
                buf.push_str(&format!("MIND_CRASH {rel}  [{reason}]\n"));
            }
            Outcome::MindUnsupported { reason } => {
                n_unsupported += 1;
                buf.push_str(&format!("MIND_UNSUPPORTED {rel}  [{reason}]\n"));
            }
            Outcome::RustOnly { reason } => {
                n_rust_only += 1;
                buf.push_str(&format!("RUST_ONLY        {rel}  [{reason}]\n"));
            }
        }
    }

    let total = rows.len();
    let summary = format!(
        "\nSUMMARY: {n_match} MATCH / {n_reject_match} REJECT_MATCH / {n_known_gap} KNOWN_GAP / {n_diverge} DIVERGE / {n_crash} MIND_CRASH / \
         {n_unsupported} MIND_UNSUPPORTED / {n_rust_only} RUST_ONLY \
         out of {total} fixtures\n"
    );
    buf.push_str(&summary);

    if n_diverge > 0 {
        buf.push_str("\nG2 FINDINGS (DIVERGE):\n");
        for (path, outcome) in rows {
            if let Outcome::Diverge { diff_preview } = outcome {
                let rel = path
                    .strip_prefix(&root)
                    .unwrap_or(path)
                    .display()
                    .to_string();
                buf.push_str(&format!("  {rel}:\n    {diff_preview}\n"));
            }
        }
    }

    buf.push_str("\nG2 KNOWN GAPS (g2_known_gaps.tsv):\n");
    for (path, outcome) in rows {
        if let Outcome::KnownGap { diff_preview } = outcome {
            let rel = path.strip_prefix(&root).unwrap_or(path).display();
            buf.push_str(&format!("  {rel}:\n    {diff_preview}\n"));
        }
    }

    buf.push_str("\nG2.2+ PORTING SCOPE (MIND_UNSUPPORTED):\n");
    for (path, outcome) in rows {
        if let Outcome::MindUnsupported { reason } = outcome {
            let rel = path
                .strip_prefix(&root)
                .unwrap_or(path)
                .display()
                .to_string();
            buf.push_str(&format!("  {rel}  [{reason}]\n"));
        }
    }

    if let Err(e) = fs::write(report_path, &buf) {
        println!("g2_differential_mlir: WARNING -- could not write report: {e}");
    }

    buf
}
