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

/// The most pairs of an old and a new line that one table holds, with one bit for each: 32 MiB.
/// tools/fmt/fmt_diff.mind has the same bound, so both formatters print one text.
const MOST_CELLS: usize = 1 << 28;

/// The equal lines at the start and at the end that get no cells, and the cells for the lines
/// between them: 0 when they are one change. The equal lines at the start stay in the table while it
/// is not above [`MOST_CELLS`].
fn table_of(old: &[&str], new: &[&str]) -> (usize, usize, usize) {
    let equal = |(a, b): &(&&str, &&str)| a == b;
    let pairs_back = old.iter().rev().zip(new.iter().rev());
    let tail = pairs_back.take_while(equal).count();
    let (n, m) = (old.len() - tail, new.len() - tail);
    let mut head = 0;
    let mut cells = n.saturating_mul(m);
    if cells > MOST_CELLS {
        head = old[..n].iter().zip(&new[..m]).take_while(equal).count();
        cells = (n - head).saturating_mul(m - head);
    }
    if cells > MOST_CELLS {
        cells = 0;
    }
    (head, tail, cells)
}

/// Compute the diff between `old` and `new` via LCS (O(n*m) DP).
///
/// Builds the longest-common-subsequence table, then backtracks to produce
/// a flat `Edit` sequence aligned with `old` (deletes and keeps) and `new`
/// (inserts and keeps). [`table_of`] says which lines need cells.
fn compute_lcs_diff(old: &[&str], new: &[&str]) -> Vec<Edit> {
    let (head, tail, cells) = table_of(old, new);
    let (old, new) = (&old[head..old.len() - tail], &new[head..new.len() - tail]);
    // The edits from the last to the first.
    let mut edits = vec![Edit::Keep; tail];
    if cells == 0 {
        edits.resize(edits.len() + new.len(), Edit::Insert);
        edits.resize(edits.len() + old.len(), Edit::Delete);
    } else {
        push_edits_back(old, new, cells, &mut edits);
    }
    edits.resize(edits.len() + head, Edit::Keep);
    edits.reverse();
    edits
}

/// Add the edits from `old` to `new`, from the last to the first, by a table of `cells` bits.
fn push_edits_back(old: &[&str], new: &[&str], cells: usize, edits: &mut Vec<Edit>) {
    let m = new.len();
    // `row[j]` is the length of the LCS of the old lines up to here and `new[..j]`. A bit says that
    // an insert at its pair is as good as a delete, or better.
    let (mut above, mut row) = (vec![0u32; m + 1], vec![0u32; m + 1]);
    let mut inserts = vec![0u64; cells.div_ceil(64)];
    for (i, line) in old.iter().enumerate() {
        for (j, other) in new.iter().enumerate() {
            row[j + 1] = if line == other {
                above[j] + 1
            } else {
                let cell = i * m + j;
                inserts[cell / 64] |= u64::from(row[j] >= above[j + 1]) << (cell % 64);
                row[j].max(above[j + 1])
            };
        }
        std::mem::swap(&mut above, &mut row);
    }
    let (mut i, mut j) = (old.len(), m);
    while i > 0 || j > 0 {
        let cell = (i.max(1) - 1) * m + j.max(1) - 1;
        if i > 0 && j > 0 && old[i - 1] == new[j - 1] {
            edits.push(Edit::Keep);
            i -= 1;
            j -= 1;
        } else if j > 0 && (i == 0 || (inserts[cell / 64] >> (cell % 64)) & 1 == 1) {
            edits.push(Edit::Insert);
            j -= 1;
        } else {
            edits.push(Edit::Delete);
            i -= 1;
        }
    }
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
