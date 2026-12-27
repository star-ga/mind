// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The edits of `check --fix`. The parentheses of E1106 are written alone and before the edits
//! of the rules: they change the tokens, so the guard of the rules would refuse them.

use std::path::Path;

use super::CheckDiagnostic;
use crate::fmt::replace::replace_source;

const RULE: &str = "type_check::E1106";

/// Give each E1106 diagnostic of `found` the edit that writes the parentheses of `source`.
pub(super) fn attach(found: &mut [CheckDiagnostic], source: &str) {
    if found.iter().all(|d| d.rule_id != RULE) {
        return;
    }
    let fix = crate::parser::bracket_fix(source);
    for d in found.iter_mut().filter(|d| d.rule_id == RULE) {
        d.auto_fix.clone_from(&fix);
    }
}

/// Write the parentheses that `fixable` asks for. `Ok(false)` when it asks for none.
pub(super) fn write(
    path: &Path,
    source: &str,
    fixable: &[&CheckDiagnostic],
) -> Result<bool, String> {
    let mixed = fixable.iter().filter(|d| d.rule_id == RULE);
    let Some(fix) = mixed.filter_map(|d| d.auto_fix.clone()).next() else {
        return Ok(false);
    };
    let fixed = apply_edits(source, &[fix])?;
    if !crate::parser::keeps_reading(source, &fixed) {
        return Err("the parentheses would change the program, so nothing is written".into());
    }
    replace_source(path, source, &fixed)?;
    Ok(true)
}

/// Apply a sorted (reverse-offset) list of non-overlapping byte-range edits.
pub(super) fn apply_edits(
    source: &str,
    edits: &[crate::lint::rule::Fix],
) -> Result<String, String> {
    let src_bytes = source.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(src_bytes.len());
    let mut cursor = 0usize;

    // Edits must be sorted in reverse order (largest start first) so we
    // process them back-to-front and rebuild the string front-to-back by
    // reversing the list here.
    let mut ordered: Vec<_> = edits.iter().collect();
    ordered.sort_by_key(|e| e.range.start);

    for edit in &ordered {
        if edit.range.start > src_bytes.len() || edit.range.end > src_bytes.len() {
            return Err(format!(
                "fix range {}..{} out of bounds (source len {})",
                edit.range.start,
                edit.range.end,
                src_bytes.len()
            ));
        }
        if edit.range.start < cursor {
            // Overlapping edit — skip.
            continue;
        }
        out.extend_from_slice(&src_bytes[cursor..edit.range.start]);
        out.extend_from_slice(edit.replacement.as_bytes());
        cursor = edit.range.end;
    }
    out.extend_from_slice(&src_bytes[cursor..]);

    String::from_utf8(out).map_err(|e| format!("fix produced invalid UTF-8: {e}"))
}
