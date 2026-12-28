// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tests of the unified diff.

use super::*;

#[test]
fn diff_identical_is_empty() {
    assert_eq!(unified_diff_str("a\nb\nc\n", "a\nb\nc\n", 3), "");
}

#[test]
fn diff_single_insert() {
    let result = unified_diff_str("a\nc\n", "a\nb\nc\n", 3);
    assert!(result.contains("+b"), "expected +b in diff:\n{result}");
}

#[test]
fn diff_single_delete() {
    let result = unified_diff_str("a\nb\nc\n", "a\nc\n", 3);
    assert!(result.contains("-b"), "expected -b in diff:\n{result}");
}

#[test]
fn diff_replace() {
    let result = unified_diff_str("hello\n", "world\n", 3);
    assert!(result.contains("-hello"), "expected -hello:\n{result}");
    assert!(result.contains("+world"), "expected +world:\n{result}");
}

// -- hunk grouping -----------------------------------------------------
//
// Expected outputs below are what `diff -U3` prints for the same two files.

/// `n` lines `l1..ln`, with each 1-based line in `replaced` spelled `L<k>`.
fn numbered(n: usize, replaced: &[usize]) -> String {
    (1..=n)
        .map(|k| {
            if replaced.contains(&k) {
                format!("L{k}\n")
            } else {
                format!("l{k}\n")
            }
        })
        .collect()
}

fn diff_of(n: usize, replaced: &[usize]) -> String {
    unified_diff_str(&numbered(n, &[]), &numbered(n, replaced), 3)
}

#[test]
fn diff_changes_seven_lines_apart_make_two_hunks() {
    // Seven unchanged lines between the changes: the panic input.
    let want = "\
@@ -1,5 +1,5 @@
 l1
-l2
+L2
 l3
 l4
 l5
@@ -7,7 +7,7 @@
 l7
 l8
 l9
-l10
+L10
 l11
 l12
 l13
";
    assert_eq!(diff_of(20, &[2, 10]), want);
}

#[test]
fn diff_changes_eight_lines_apart_make_two_hunks() {
    let want = "\
@@ -1,5 +1,5 @@
 l1
-l2
+L2
 l3
 l4
 l5
@@ -8,7 +8,7 @@
 l8
 l9
 l10
-l11
+L11
 l12
 l13
 l14
";
    assert_eq!(diff_of(20, &[2, 11]), want);
}

#[test]
fn diff_changes_six_lines_apart_share_one_hunk() {
    // Six unchanged lines is exactly 2 * context: the windows touch, so the
    // changes merge; one more line (seven, above) splits them.
    let want = "\
@@ -1,12 +1,12 @@
 l1
-l2
+L2
 l3
 l4
 l5
 l6
 l7
 l8
-l9
+L9
 l10
 l11
 l12
";
    assert_eq!(diff_of(20, &[2, 9]), want);
}

#[test]
fn diff_overlapping_changes_chain_into_one_hunk_then_split() {
    let chained = "\
@@ -1,17 +1,17 @@
 l1
-l2
+L2
 l3
 l4
 l5
 l6
 l7
-l8
+L8
 l9
 l10
 l11
 l12
 l13
-l14
+L14
 l15
 l16
 l17
";
    assert_eq!(diff_of(20, &[2, 8, 14]), chained);

    let tail = "\
@@ -19,6 +19,6 @@
 l19
 l20
 l21
-l22
+L22
 l23
 l24
";
    assert_eq!(diff_of(24, &[2, 8, 14, 22]), format!("{chained}{tail}"));
}

#[test]
fn diff_first_and_last_line_changed() {
    let want = "\
@@ -1,4 +1,4 @@
-l1
+L1
 l2
 l3
 l4
@@ -9,4 +9,4 @@
 l9
 l10
 l11
-l12
+L12
";
    assert_eq!(diff_of(12, &[1, 12]), want);
}

#[test]
fn diff_change_near_end_clamps_hunk_end() {
    // Only one line of trailing context exists; the hunk must stop at the end.
    let want = "\
@@ -6,5 +6,5 @@
 l6
 l7
 l8
-l9
+L9
 l10
";
    assert_eq!(diff_of(10, &[9]), want);
}

#[test]
fn diff_clustered_changes_keep_full_trailing_context() {
    let want = "\
@@ -1,6 +1,6 @@
-l1
+L1
 l2
-l3
+L3
 l4
 l5
 l6
";
    assert_eq!(diff_of(12, &[1, 3]), want);
}

#[test]
fn diff_unchanged_inputs_emit_nothing() {
    assert_eq!(diff_of(25, &[]), "");
    assert_eq!(unified_diff_str("", "", 3), "");
    assert_eq!(unified_diff_str("a\nb", "a\nb", 3), "");
}

#[test]
fn hunk_ranges_stay_in_bounds_for_every_change_pattern() {
    for context in 0..=4usize {
        for n in 0..=12usize {
            for mask in 0u32..(1 << n) {
                let changed: Vec<usize> = (0..n).filter(|k| (mask >> *k) & 1 == 1).collect();
                let ranges = hunk_ranges(&changed, n, context);
                let tag = format!("n={n} context={context} changed={changed:?} -> {ranges:?}");

                assert_eq!(ranges.is_empty(), changed.is_empty(), "{tag}");
                let mut covered = Vec::new();
                for &(start, end) in &ranges {
                    assert!(start < end && end <= n, "out of bounds: {tag}");
                    let inside: Vec<usize> = changed
                        .iter()
                        .copied()
                        .filter(|k| (start..end).contains(k))
                        .collect();
                    let (first, last) = (inside[0], inside[inside.len() - 1]);
                    assert_eq!(start, first.saturating_sub(context), "start: {tag}");
                    assert_eq!(end, (last + 1 + context).min(n), "end: {tag}");
                    covered.extend(inside);
                }
                assert_eq!(covered, changed, "every change in exactly one hunk: {tag}");
                for pair in ranges.windows(2) {
                    assert!(pair[0].1 < pair[1].0, "hunks touch or overlap: {tag}");
                }
            }
        }
    }
}

/// Apply a unified diff (no file header) to `old`, checking every context
/// and deleted line against it and that hunks are ordered and disjoint.
fn apply_unified(old: &str, diff: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let mut out: Vec<&str> = Vec::new();
    let mut pos = 0usize;
    for line in diff.lines() {
        if let Some(header) = line.strip_prefix("@@ -") {
            let start: usize = header
                .split([',', ' '])
                .next()
                .and_then(|s| s.parse().ok())
                .expect("hunk header start");
            assert!(start > pos, "hunks overlap or are out of order:\n{diff}");
            out.extend(&old_lines[pos..start - 1]);
            pos = start - 1;
        } else if let Some(text) = line.strip_prefix('+') {
            out.push(text);
        } else {
            let text = &line[1..];
            assert_eq!(old_lines[pos], text, "context/delete mismatch:\n{diff}");
            if line.starts_with(' ') {
                out.push(text);
            }
            pos += 1;
        }
    }
    out.extend(&old_lines[pos..]);
    out.iter().map(|l| format!("{l}\n")).collect()
}

#[test]
fn diff_applies_back_to_the_new_text_for_scattered_edits() {
    // Deterministic pseudo-random edits at several densities, every context.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % 100
    };
    for density in [3u64, 8, 20, 45, 80] {
        for round in 0..40 {
            let old: Vec<String> = (0..40).map(|k| format!("o{k}")).collect();
            let mut new: Vec<String> = Vec::new();
            for (k, line) in old.iter().enumerate() {
                let r = next();
                if r >= density {
                    new.push(line.clone());
                } else if r % 3 == 0 {
                    new.push(format!("n{round}_{k}"));
                } else if r % 3 == 1 {
                    new.push(line.clone());
                    new.push(format!("i{round}_{k}"));
                } // else: line deleted
            }
            let (old, new) = (old.join("\n") + "\n", new.join("\n") + "\n");
            for context in 1..=3 {
                let diff = unified_diff_str(&old, &new, context);
                assert_eq!(apply_unified(&old, &diff), new, "context={context}\n{diff}");
            }
        }
    }
}

/// A table has at most 2^28 cells, one bit for each.
#[test]
fn a_table_has_a_bound_of_cells() {
    let table = |old: &str, new: &str| {
        let (old, new): (Vec<_>, Vec<_>) = (old.lines().collect(), new.lines().collect());
        table_of(&old, &new)
    };
    let changed = |n: usize| (1..=n).collect::<Vec<_>>();
    let full = 16_384;
    let old = numbered(full, &[]);
    let all = numbered(full, &changed(full));
    assert_eq!(table(&old, &all), (0, 0, 1 << 28));
    let one_more = numbered(full + 1, &changed(full + 1));
    assert_eq!(table(&old, &one_more), (0, 0, 0));
    // The equal lines at the start leave the table only above the bound.
    let (few, one) = (numbered(40, &[]), numbered(40, &[20]));
    assert_eq!(table(&few, &one), (0, 20, 400));
    let (many, one) = (numbered(40_000, &[]), numbered(40_000, &[20_000]));
    assert_eq!(table(&many, &one), (19_999, 20_000, 1));
}

/// One bit for each pair of these lines would be 200 MB, and the file has one change.
#[test]
fn one_changed_line_of_many_needs_no_large_table() {
    let diff = diff_of(40_000, &[20_000]);
    assert!(
        diff.starts_with("@@ -19997,7 +19997,7 @@\n l19997\n"),
        "{diff}"
    );
    assert_eq!(diff.lines().count(), 9);
}

/// Above the bound all lines between the equal ones at both ends are one change.
#[test]
fn many_changed_lines_are_one_change() {
    let changed: Vec<usize> = (5..17_005).collect();
    let diff = diff_of(17_010, &changed);
    let count = |mark: char| diff.lines().filter(|l| l.starts_with(mark)).count();
    assert_eq!(
        [count('@'), count('-'), count('+'), count(' ')],
        [1, 17_000, 17_000, 6]
    );
    assert!(diff.starts_with("@@ -2,17006 +2,17006 @@\n l2\n l3\n l4\n-l5\n-l6\n"));
    assert!(diff.ends_with("+L17004\n l17005\n l17006\n l17007\n"));
}
