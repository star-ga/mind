// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Known cross-engine divergences, listed in ONE table with their ledger row.
//!
//! `known_divergence.tsv` holds one reproducer per row and the outcome token each
//! engine is pinned to. The run executes every reproducer on the engines and
//! asserts the observed tokens EQUAL the pins and that the engines still
//! DISAGREE. A silent repair (the engines now agree) and a silent change (a
//! token moved) both fail the run. A row whose engine is not callable here is
//! reported NOT_HIT, never dropped.
//!
//! Cells: `row name probe reference native mlir mic3-vm ir-interp mindc-test
//! source closed`, tab separated, `\n` for a line break in `source` / `closed`.
//! A pin of `?` means observe-only and is refused by the table test below.
//!
//! A repaired reproducer leaves the table for `REPAIRED`, which measures the agreement
//! of every engine that runs it on each run.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use super::proc_legs::{MLIR_BACKEND, NATIVE_BACKEND, run_driver};
use super::{ENGINES, Out, eval_legs};

const TABLE: &str = include_str!("../known_divergence.tsv");

/// Reproducers that diverged once, in the cells of the table: every engine that runs one
/// returns its reference now.
/// Row 209 (`MINDC-TEST-RUNNER-VEC-ZEROED-INT`): an alias of an `array<T>` taken before a push
/// reads the grown length through the field `.length`. The native lane refuses the array type.
const REPAIRED: &str = concat!(
    "209\tarray_alias_push\t5\t551\trefused\tv:551\tv:551\tna\tv:551\t",
    "pub fn f(a: i64) -> i64 {\\n    let xs: array<i64> = [1, 2, 3, 4];\\n    let view = xs;\\n",
    "    xs.push(a);\\n    return view.length * 100 + xs.length * 10 + view[0];\\n}\\n\t-\n",
);

struct Row {
    id: String,
    name: String,
    probe: i64,
    reference: String,
    pins: Vec<String>,
    source: String,
    closed: String,
}

fn parse_row(line: &str) -> Row {
    let c: Vec<&str> = line.split('\t').collect();
    assert_eq!(
        c.len(),
        11,
        "known_divergence.tsv: a row has 11 tab-separated cells, this one has {}: {line}",
        c.len()
    );
    Row {
        id: c[0].to_string(),
        name: c[1].to_string(),
        probe: c[2]
            .parse()
            .unwrap_or_else(|e| panic!("known_divergence.tsv: probe {:?}: {e}", c[2])),
        reference: c[3].to_string(),
        pins: c[4..9].iter().map(|s| s.to_string()).collect(),
        source: c[9].replace("\\n", "\n"),
        closed: c[10].replace("\\n", "\n"),
    }
}

fn rows(table: &str) -> Vec<Row> {
    table
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(parse_row)
        .collect()
}

/// Run one reproducer on the five engines at its probe.
fn observe(bin: &Path, dir: &Path, row: &Row) -> Vec<Out> {
    let work = dir.join(format!("known_{}_{}", row.id, row.name));
    fs::create_dir_all(&work).unwrap_or_else(|e| panic!("create {}: {e}", work.display()));
    let probes = [row.probe];
    let refs = [row.reference.parse::<i64>().ok()];
    let closed = if row.closed == "-" {
        Out::Na("no top-level form for this reproducer".into())
    } else {
        eval_legs::run_closed(&row.closed)
    };
    vec![
        run_driver(bin, NATIVE_BACKEND, &work, &row.source, &probes).swap_remove(0),
        run_driver(bin, MLIR_BACKEND, &work, &row.source, &probes).swap_remove(0),
        eval_legs::mic3_vm(bin, &work, &row.source, &probes).swap_remove(0),
        closed,
        eval_legs::mindc_test(bin, &work, &row.name, &row.source, &probes, &refs).swap_remove(0),
    ]
}

/// The token as the divergence test sees it: a value stays itself, every failure
/// (a trap, a panic, an error, a nonzero exit) is the one token `failure`, and an
/// engine that did not apply (`na`, `refused`) takes no part.
fn comparable(token: &str) -> Option<String> {
    match token {
        "na" | "refused" => None,
        t if t.starts_with("v:") || t == "ok" => Some(t.to_string()),
        _ => Some("failure".to_string()),
    }
}

/// Check every row; returns the text the final report prints. Panics when a row
/// drifted from its pins or no longer diverges. Rows run on x86_64 hosts only:
/// the pinned traps are x86_64 behaviour (a divide by zero is not a trap on
/// every ISA), so another host reports the rows as not evaluated.
pub fn check_all(bin: &Path, dir: &Path) -> String {
    if cfg!(target_arch = "x86_64") {
        let known = rows(TABLE);
        let repaired = rows(REPAIRED);
        known
            .iter()
            .map(|row| check_row(bin, dir, row))
            .chain(repaired.iter().map(|row| check_repaired(bin, dir, row)))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        format!(
            "known-divergence rows: NOT_EVALUATED on {} (the pins are x86_64 trap behaviour)",
            std::env::consts::ARCH
        )
    }
}

fn check_row(bin: &Path, dir: &Path, row: &Row) -> String {
    let callable = row.pins.iter().any(|p| p != "-");
    if callable {
        check_callable_row(bin, dir, row)
    } else {
        format!(
            "known row {} ({}): NOT_HIT: its engine is the pure-MIND oracle libmindc_mind.so, \
             which has no committed artifact and may not be built by this test",
            row.id, row.name
        )
    }
}

/// A repaired row holds: the tokens equal the pins, and the engines that ran it gave one
/// result, the reference.
fn check_repaired(bin: &Path, dir: &Path, row: &Row) -> String {
    let distinct = observe_pinned(bin, dir, row);
    assert_eq!(
        distinct,
        BTreeSet::from([format!("v:{}", row.reference)]),
        "repaired row {} ({}) diverges again",
        row.id,
        row.name
    );
    format!(
        "repaired row {} ({}): AGREES on {distinct:?}",
        row.id, row.name
    )
}

/// Run a row, compare its tokens with the pins, and return the distinct results of the
/// engines that took part.
fn observe_pinned(bin: &Path, dir: &Path, row: &Row) -> BTreeSet<String> {
    let observed = observe(bin, dir, row);
    let tokens: Vec<String> = observed.iter().map(Out::token).collect();
    let seen: Vec<String> = ENGINES
        .iter()
        .zip(&observed)
        .map(|(e, o)| format!("{e}={}", o.detail()))
        .collect();
    println!(
        "KNOWN_OBSERVED row={} name={} probe={} reference={} {}",
        row.id,
        row.name,
        row.probe,
        row.reference,
        seen.join(" ")
    );
    let mut drift: Vec<String> = Vec::new();
    for (k, engine) in ENGINES.iter().enumerate() {
        if row.pins[k] != "?" && row.pins[k] != tokens[k] {
            drift.push(format!(
                "{engine}: pinned {} but observed {}",
                row.pins[k], tokens[k]
            ));
        }
    }
    assert!(
        drift.is_empty(),
        "known divergence row {} ({}) CHANGED silently: {}. If an engine was fixed, update \
         the pin in the same commit as the fix and name the ledger row.",
        row.id,
        row.name,
        drift.join("; ")
    );
    tokens.iter().filter_map(|t| comparable(t)).collect()
}

fn check_callable_row(bin: &Path, dir: &Path, row: &Row) -> String {
    let distinct = observe_pinned(bin, dir, row);
    let unpinned = row.pins.iter().any(|p| p == "?");
    assert!(
        unpinned || distinct.len() >= 2,
        "known divergence row {} ({}) is REPAIRED silently: every engine that ran now \
         returns {:?}. Remove the row in the same commit as the fix.",
        row.id,
        row.name,
        distinct
    );
    let verdict = if unpinned {
        "OBSERVED_UNPINNED"
    } else {
        "HIT (still divergent)"
    };
    format!("known row {} ({}): {verdict}", row.id, row.name)
}

#[test]
fn known_divergence_table_is_fully_pinned() {
    let all = rows(TABLE);
    assert!(!all.is_empty(), "known_divergence.tsv lists no row");
    for row in &all {
        assert!(
            ["197", "209", "215"].contains(&row.id.as_str()),
            "row {} names no ledger row of 197, 209, 215",
            row.id
        );
        assert!(
            row.pins.iter().all(|p| p != "?"),
            "row {} ({}) still has an observe-only `?` pin",
            row.id,
            row.name
        );
    }
}
