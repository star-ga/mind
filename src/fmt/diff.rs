// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The unified diff of `mindc fmt --diff`, written by hand with no external dependency.

/// Print a unified diff between `old` and `new` to stdout.
///
/// Uses Myers LCS to compute the edit script. Context lines: 3.
pub fn print_unified_diff(old: &str, new: &str) {
    let diff = unified_diff_str(old, new, 3);
    print!("{diff}");
}

/// Produce a unified diff string between `old` and `new`.
///
/// `context` is the number of surrounding unchanged lines to include in each hunk.
pub fn unified_diff_str(old: &str, new: &str, context: usize) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();

    let edit_script = compute_lcs_diff(&old_lines, &new_lines);
    build_unified_hunks(&old_lines, &new_lines, &edit_script, context)
}

/// Edit operations relative to the old sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edit {
    /// Keep: appears in both sequences.
    Keep,
    /// Delete: only in old.
    Delete,
    /// Insert: only in new.
    Insert,
}

/// Compute the diff between `old` and `new` via LCS (O(n*m) DP).
///
/// Builds the longest-common-subsequence table, then backtracks to produce
/// a flat `Edit` sequence aligned with `old` (deletes and keeps) and `new`
/// (inserts and keeps).
fn compute_lcs_diff(old: &[&str], new: &[&str]) -> Vec<Edit> {
    let n = old.len();
    let m = new.len();

    // dp[i][j] = length of LCS of old[..i] and new[..j].
    // Flat row-major layout: index as dp[i * (m+1) + j].
    let mut dp = vec![0u32; (n + 1) * (m + 1)];
    for i in 1..=n {
        for j in 1..=m {
            dp[i * (m + 1) + j] = if old[i - 1] == new[j - 1] {
                dp[(i - 1) * (m + 1) + (j - 1)] + 1
            } else {
                dp[(i - 1) * (m + 1) + j].max(dp[i * (m + 1) + (j - 1)])
            };
        }
    }

    // Backtrack to build the edit sequence (reversed, then flipped).
    let mut edits: Vec<Edit> = Vec::with_capacity(n + m);
    let mut i = n;
    let mut j = m;
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && old[i - 1] == new[j - 1] {
            edits.push(Edit::Keep);
            i -= 1;
            j -= 1;
        } else if j > 0 && (i == 0 || dp[i * (m + 1) + (j - 1)] >= dp[(i - 1) * (m + 1) + j]) {
            edits.push(Edit::Insert);
            j -= 1;
        } else {
            edits.push(Edit::Delete);
            i -= 1;
        }
    }
    edits.reverse();
    edits
}

/// Build the unified-diff string from an edit script.
fn build_unified_hunks(old: &[&str], new: &[&str], edits: &[Edit], context: usize) -> String {
    // Build a flat list of per-line items: (old_line, new_line, edit).
    // old_line / new_line are the 1-based line numbers (0 = not present).
    struct Line {
        old_no: usize,
        new_no: usize,
        edit: Edit,
    }

    let mut lines: Vec<Line> = Vec::with_capacity(old.len() + new.len());
    let mut oi = 0usize;
    let mut ni = 0usize;

    for &edit in edits {
        match edit {
            Edit::Keep => {
                lines.push(Line {
                    old_no: oi + 1,
                    new_no: ni + 1,
                    edit,
                });
                oi += 1;
                ni += 1;
            }
            Edit::Delete => {
                lines.push(Line {
                    old_no: oi + 1,
                    new_no: 0,
                    edit,
                });
                oi += 1;
            }
            Edit::Insert => {
                lines.push(Line {
                    old_no: 0,
                    new_no: ni + 1,
                    edit,
                });
                ni += 1;
            }
        }
    }

    // Group into hunks: runs of changed lines padded with `context` lines.
    let mut out = String::new();
    let n = lines.len();
    let changed: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| l.edit != Edit::Keep)
        .map(|(k, _)| k)
        .collect();

    for (hunk_start, hunk_end) in hunk_ranges(&changed, n, context) {
        // Compute hunk header @@ -old_start,old_count +new_start,new_count @@
        let old_start = lines[hunk_start].old_no.max(1);
        let new_start = lines[hunk_start].new_no.max(1);
        let old_count = lines[hunk_start..hunk_end]
            .iter()
            .filter(|l| l.edit != Edit::Insert)
            .count();
        let new_count = lines[hunk_start..hunk_end]
            .iter()
            .filter(|l| l.edit != Edit::Delete)
            .count();

        out.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            old_start, old_count, new_start, new_count
        ));

        for line in &lines[hunk_start..hunk_end] {
            let text = match line.edit {
                Edit::Keep => {
                    let idx = line.old_no.saturating_sub(1);
                    old.get(idx).copied().unwrap_or("")
                }
                Edit::Delete => {
                    let idx = line.old_no.saturating_sub(1);
                    old.get(idx).copied().unwrap_or("")
                }
                Edit::Insert => {
                    let idx = line.new_no.saturating_sub(1);
                    new.get(idx).copied().unwrap_or("")
                }
            };
            let prefix = match line.edit {
                Edit::Keep => ' ',
                Edit::Delete => '-',
                Edit::Insert => '+',
            };
            out.push(prefix);
            out.push_str(text);
            out.push('\n');
        }
    }

    out
}

/// Split the changed-line indices into hunk ranges `[start, end)` over `n` lines.
///
/// `changed` is strictly increasing with every index below `n`.  Changes
/// separated by at most `2 * context` unchanged lines share one hunk, because
/// their context windows touch or overlap.  Each hunk is padded with `context`
/// lines on both sides and clamped to `[0, n)`, so `start < end <= n` always
/// holds and consecutive hunks never overlap.
fn hunk_ranges(changed: &[usize], n: usize, context: usize) -> Vec<(usize, usize)> {
    let max_gap = context.saturating_mul(2);
    let mut ranges = Vec::new();
    let mut k = 0;
    while k < changed.len() {
        let first = changed[k];
        let mut last = first;
        k += 1;
        while k < changed.len() && changed[k].saturating_sub(last + 1) <= max_gap {
            last = changed[k];
            k += 1;
        }
        ranges.push((
            first.saturating_sub(context),
            last.saturating_add(1).saturating_add(context).min(n),
        ));
    }
    ranges
}

#[cfg(test)]
mod tests;
