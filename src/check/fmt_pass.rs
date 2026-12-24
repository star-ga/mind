// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `fmt` phase of `mindc check`: a file whose layout differs from what
//! `mindc fmt` would write fails with `fmt::drift`, and a file the formatter
//! refuses to lay out (it would drop source) is reported, never passed unchecked.
//! Until 0.11 the drift is a warning in a file with a form that 0.10.6 laid out in another way
//! or not at all.

use std::path::Path;

use super::{CheckDiagnostic, CheckPhase, CheckSeverity, offset_to_line_col};
use crate::fmt::format_source;
use crate::project::MindcraftConfig;

/// Format-check: parse + format; if output differs from source, emit a
/// `fmt::drift` diagnostic pointing at the first differing line.
pub(super) fn check_fmt(
    path: &Path,
    source: &str,
    config: &MindcraftConfig,
    out: &mut Vec<CheckDiagnostic>,
) {
    let formatted = match format_source(source, &config.format) {
        Ok(f) => f,
        // A formatter gap, not the user's: say so rather than pass the file unchecked.
        Err(crate::fmt::FmtError::Unsafe { line, col, reason }) => {
            out.push(unformattable(path, line, col, &reason.to_string()));
            return;
        }
        Err(crate::fmt::FmtError::ParseError(_)) => return, // let type-check surface it
        Err(why) => {
            let mut found = unformattable(path, 1, 1, &why.to_string());
            if matches!(why, crate::fmt::FmtError::Options) {
                found.severity = CheckSeverity::Error;
            }
            out.push(found);
            return;
        }
    };

    if formatted == source {
        return;
    }

    // Find the first differing line for a precise location.
    let (line, col) = first_diff_position(source, &formatted);
    // `mindc fmt` must not be named as the fix of a file that it refuses.
    if let Some(why) = crate::fmt::cli::mind_tool::refusal(source, &config.format) {
        out.push(unformattable(path, line, col, &why));
        return;
    }

    // 0.10.6 passed such a file as it was. 0.11 makes its drift an error.
    let (severity, note) = if crate::fmt::other_layout_or_none_in_0_10_6(source) {
        (CheckSeverity::Warn, "; this is an error from 0.11 on")
    } else {
        (CheckSeverity::Error, "")
    };
    out.push(CheckDiagnostic {
        file: path.to_path_buf(),
        line,
        col,
        severity,
        message: format!("file is not formatted; run `mindc fmt` to fix{note}"),
        rule_id: "fmt::drift".to_string(),
        phase: CheckPhase::Fmt,
        help: Some("run `mindc fmt <file>` to auto-format".to_string()),
        // fmt::drift is fixed by rewriting the whole file; no byte-range fix.
        auto_fix: None,
    });
}

fn unformattable(path: &Path, line: usize, col: usize, reason: &str) -> CheckDiagnostic {
    CheckDiagnostic {
        file: path.to_path_buf(),
        line,
        col,
        severity: CheckSeverity::Warn,
        message: format!(
            "the formatter cannot lay out this file and keep the program ({reason}), \
             so its formatting was not checked"
        ),
        rule_id: "fmt::unformattable".to_string(),
        phase: CheckPhase::Fmt,
        help: None,
        auto_fix: None,
    }
}

/// Find the (1-based line, 1-based col) of the first byte where `a` and `b`
/// differ. Falls back to (1, 1) if identical (should not occur when called
/// after a drift check).
fn first_diff_position(a: &str, b: &str) -> (usize, usize) {
    let diff_offset = a
        .bytes()
        .zip(b.bytes())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()));
    offset_to_line_col(a, diff_offset)
}
