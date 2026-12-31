// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The files whose texts are known to differ, one row each in `g2_known_gaps.tsv`.
//!
//! The front end written in MIND has no text for a constant list at the top of a file: it writes
//! `const.i64 0`. `mindc --emit-ir` writes a list of `i64`, and no line for a list of `f64`.
//!
//! A row is no tolerance. It holds the digest of the source and the digest of both texts, so these
//! are red: a file without a row that differs, a file that differs in another way, one that agrees
//! now, and one that is gone. The list gets shorter and never longer.

use super::{Outcome, build_diff_preview, repo_root};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// How many rows the list has. It goes down with each file that agrees.
const ROWS: usize = 12;

/// The digest of the source and the digest of both texts, by path.
type Rows<'a> = BTreeMap<&'a str, (&'a str, &'a str)>;

fn rows(table: &str) -> Rows<'_> {
    let lines = table
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'));
    let mut rows = Rows::new();
    for line in lines {
        let [path, source, texts] = line.split('\t').collect::<Vec<_>>()[..] else {
            panic!("malformed row of a known gap: {line}");
        };
        assert!(rows.insert(path, (source, texts)).is_none(), "{path} twice");
    }
    rows
}

fn known() -> Rows<'static> {
    let rows = rows(include_str!("../fixtures/g2_known_gaps.tsv"));
    assert_eq!(rows.len(), ROWS, "rows of g2_known_gaps.tsv");
    rows
}

/// The digest of the source, and the one of the text of `mindc` and of the front end in MIND.
fn measured(source: &[u8], [rust, mind]: [&[u8]; 2]) -> (String, String) {
    let length = (rust.len() as u64).to_le_bytes();
    let texts = [&length[..], rust, mind].concat();
    let digest = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    (digest(source), digest(&texts))
}

fn relative(root: &Path, path: &Path) -> String {
    let path = path.strip_prefix(root).unwrap_or(path);
    path.to_string_lossy().into_owned()
}

/// What two texts that differ say of `fixture`.
pub(super) fn judge(fixture: &Path, source: &[u8], texts: [&[u8]; 2]) -> Outcome {
    classify(&relative(&repo_root(), fixture), source, texts, &known())
}

fn classify(path: &str, source: &[u8], texts: [&[u8]; 2], rows: &Rows<'_>) -> Outcome {
    let diff_preview = build_diff_preview(texts[0], texts[1]);
    let (source, both) = measured(source, texts);
    match rows.get(path) {
        Some(row) if *row == (&*source, &*both) => Outcome::KnownGap { diff_preview },
        row => {
            let row = row.map_or("no known gap", |_| "not the difference of its row");
            Outcome::Diverge {
                diff_preview: format!("{diff_preview}\n  {row}; measured {source} {both}"),
            }
        }
    }
}

/// Each row of the list must be a file that still differs as the row says.
pub(super) fn assert_exact(root: &Path, outcomes: &[(PathBuf, Outcome)]) {
    let is_gap = |outcome: &Outcome| matches!(outcome, Outcome::KnownGap { .. });
    let seen = outcomes.iter();
    let seen = seen.map(|(path, outcome)| (relative(root, path), is_gap(outcome)));
    let faults = stale(&known(), &seen.collect());
    assert!(
        faults.is_empty(),
        "G2.1 GATE FAILED: {} row(s) of g2_known_gaps.tsv hold no longer:\n  {}",
        faults.len(),
        faults.join("\n  ")
    );
}

fn stale(rows: &Rows<'_>, seen: &BTreeMap<String, bool>) -> Vec<String> {
    let fault = |path: &&str| match seen.get(*path) {
        Some(true) => None,
        Some(false) => Some(format!("{path}: it has another outcome now")),
        None => Some(format!("{path}: no such file was compared")),
    };
    rows.keys().filter_map(fault).collect()
}

#[test]
fn a_row_holds_for_its_source_and_its_two_texts_only() {
    let texts: [&[u8]; 2] = [b"%0 = const.array[i64; 1] @A = [7]", b"%0 = const.i64 0"];
    let (source, both) = measured(b"const A: [i64; 1] = [7]", texts);
    let table = format!("# path\tsource\ttexts\na.mind\t{source}\t{both}\n");
    let rows = rows(&table);
    let ends = |path: &str, source: &str, texts| classify(path, source.as_bytes(), texts, &rows);
    let gap = ends("a.mind", "const A: [i64; 1] = [7]", texts);
    assert!(matches!(gap, Outcome::KnownGap { .. }));
    let others = [
        ("b.mind", "const A: [i64; 1] = [7]", texts),
        ("a.mind", "const A: [i64; 1] = [8]", texts),
        (
            "a.mind",
            "const A: [i64; 1] = [7]",
            [texts[0], b"%0 = const.i64 1"],
        ),
        ("a.mind", "const A: [i64; 1] = [7]", [texts[1], texts[0]]),
    ];
    for (path, source, texts) in others {
        let found = ends(path, source, texts);
        assert!(matches!(found, Outcome::Diverge { .. }), "{path} {source}");
    }
}

#[test]
fn a_file_that_agrees_or_is_gone_leaves_a_stale_row() {
    let rows = Rows::from([("a.mind", ("1", "2")), ("b.mind", ("3", "4"))]);
    let seen = |all: &[(&str, bool)]| {
        let all = all.iter().map(|(path, gap)| (path.to_string(), *gap));
        stale(&rows, &all.collect())
    };
    assert!(seen(&[("a.mind", true), ("b.mind", true), ("c.mind", false)]).is_empty());
    assert_eq!(seen(&[("a.mind", true), ("b.mind", false)]).len(), 1);
    assert_eq!(seen(&[("a.mind", true)]).len(), 1);
}
