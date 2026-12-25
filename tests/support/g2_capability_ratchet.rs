// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! New support cannot compensate for a previously supported fixture refusing.

use super::Outcome;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Output,
};

/// The rows with the verdict REFUSED: (code, words of the message) by path.
type Refusals<'a> = BTreeMap<&'a str, (&'a str, &'a str)>;

/// This verdict is for three programs that give a record of another layout. A new row needs a review.
const REFUSED_ROWS: usize = 3;

/// The reason of a program that the reference refuses: its exit status and its messages.
pub(super) fn refusal(result: &Output) -> String {
    let code = result.status.code().unwrap_or(-1);
    let text = String::from_utf8_lossy(&result.stderr);
    format!("mindc --emit-ir exit {code}: {text}")
}

/// The reference refuses the program, and its first error has this code and these words.
fn refused_as(outcome: &Outcome, code: &str, words: &str) -> bool {
    let Outcome::RustOnly { reason } = outcome else {
        return false;
    };
    let first = reason.lines().find(|l| l.contains("error["));
    first.is_some_and(|l| l.contains(&format!("[{code}]")) && l.contains(words))
}

fn verdict(path: &str, outcome: &Outcome, refusals: &Refusals) -> &'static str {
    match (outcome, refusals.get(path)) {
        (o, Some((code, words))) if refused_as(o, code, words) => "REFUSED",
        (Outcome::Match, _) => "MATCH",
        (Outcome::RejectMatch, _) => "REJECT_MATCH",
        _ => "NOT_PRESERVED",
    }
}

fn changed_cases<'a>(
    expected: &BTreeMap<&'a str, &'a str>,
    observed: &BTreeMap<&'a str, &'a str>,
) -> Vec<&'a str> {
    expected
        .iter()
        .filter_map(|(path, required)| (observed.get(path) != Some(required)).then_some(*path))
        .collect()
}

pub(super) fn assert_preserved(root: &Path, rows: &[(PathBuf, Outcome)]) {
    let mut expected = BTreeMap::new();
    let mut refusals = Refusals::new();
    let mut stale = Vec::new();
    for line in include_str!("../fixtures/g2_expected_outcomes.tsv").lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        let path = fields[0];
        match fields[..] {
            [_, "MATCH" | "REJECT_MATCH", _] => {}
            [_, "REFUSED", _, code, words] if !code.is_empty() && !words.is_empty() => {
                refusals.insert(path, (code, words));
            }
            _ => panic!("malformed G2 capability row: {line}"),
        }
        let bytes = fs::read(root.join(path)).expect("pinned G2 fixture is missing");
        let digest = format!("{:x}", Sha256::digest(bytes));
        println!(
            "G2 row {path} hash={digest} pinned={} required={}",
            fields[2], fields[1]
        );
        if digest != fields[2] {
            stale.push(format!("{path} measured={digest} pinned={}", fields[2]));
        }
        assert!(
            expected.insert(path, fields[1]).is_none(),
            "duplicate G2 fixture {path}"
        );
    }
    assert!(
        !expected.is_empty(),
        "G2 capability baseline must not be empty"
    );
    assert_eq!(
        refusals.len(),
        REFUSED_ROWS,
        "rows with the verdict REFUSED"
    );
    let names: Vec<_> = rows
        .iter()
        .map(|(path, outcome)| {
            let path = path.strip_prefix(root).expect("G2 fixture escaped repo");
            let name = path.to_string_lossy().into_owned();
            let status = verdict(&name, outcome, &refusals);
            (name, status)
        })
        .collect();
    let observed: BTreeMap<_, _> = names
        .iter()
        .map(|(name, status)| (name.as_str(), *status))
        .collect();
    for (path, required) in &expected {
        let seen = observed.get(path).copied().unwrap_or("UNMEASURED");
        println!("G2 outcome {path} measured={seen} required={required}");
    }
    let changed = changed_cases(&expected, &observed);
    assert!(
        stale.is_empty() && changed.is_empty(),
        "G2 capability regressions (new matches cannot offset them): stale={stale:?} outcomes={changed:?}"
    );
}

#[test]
fn a_new_match_cannot_hide_a_previous_match_refusing() {
    let required = BTreeMap::from([("old.mind", "MATCH")]);
    let balanced = BTreeMap::from([("old.mind", "NOT_PRESERVED"), ("new.mind", "MATCH")]);
    assert_eq!(changed_cases(&required, &balanced), vec!["old.mind"]);
    let preserved = BTreeMap::from([("old.mind", "MATCH"), ("new.mind", "MATCH")]);
    assert!(changed_cases(&required, &preserved).is_empty());
    assert_eq!(changed_cases(&required, &BTreeMap::new()), vec!["old.mind"]);
    let rejected = BTreeMap::from([("old.mind", "REJECT_MATCH")]);
    assert_eq!(changed_cases(&required, &rejected), vec!["old.mind"]);
}

#[test]
fn a_refused_row_wants_its_code_and_its_words() {
    let rows = Refusals::from([("p.mind", ("E2001", "this is the type `B`"))]);
    let ends = |outcome: Outcome| verdict("p.mind", &outcome, &rows);
    let refused = |text: &str| Outcome::RustOnly {
        reason: format!("mindc --emit-ir exit 1: {text}"),
    };
    let right = "error[type-check][E2001]: expected the type `A` here, and this is the type `B`";
    assert_eq!(ends(refused(right)), "REFUSED");
    // The program is accepted.
    assert_eq!(ends(Outcome::Match), "MATCH");
    // Another code, other words, and another error in front of the right one.
    assert_eq!(
        ends(refused(&right.replace("2001", "2002"))),
        "NOT_PRESERVED"
    );
    assert_eq!(ends(refused(&right.replace("`B`", "`C`"))), "NOT_PRESERVED");
    let second = format!("error[parse][E1001]: x\n{right}");
    assert_eq!(ends(refused(&second)), "NOT_PRESERVED");
    // The reference accepts the program, and only the compiler in MIND refuses it.
    let reason = right.to_string();
    assert_eq!(ends(Outcome::MindUnsupported { reason }), "NOT_PRESERVED");
    // A program with no such row does not get the verdict.
    assert_eq!(verdict("q.mind", &refused(right), &rows), "NOT_PRESERVED");
}
