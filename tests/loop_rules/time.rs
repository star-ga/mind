// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The time gate: one image runs with two secrets under `valgrind --tool=lackey`. The instructions
//! of the program itself and the addresses that they read and write must be the same. The loader
//! of the system does not count: it reads an address that changes from run to run.

use crate::common::gate::{Absent, enforce_real_backend, skipped_because};
use crate::run::{build, names};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

/// Where valgrind can put an image: one that can move, or one with a fixed place.
const BASES: [u64; 4] = [0x400_0000, 0x10_8000, 0x40_0000, 0];

/// What one run gave: its first line, its own instructions, and the addresses of its data.
#[derive(PartialEq)]
struct Trace {
    value: String,
    instructions: Vec<u64>,
    data: Vec<String>,
}

/// The entry point of the image and the end of its last segment.
fn extent(image: &[u8]) -> (u64, u64) {
    let word = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().expect("8 bytes"));
    let half = |at: usize| usize::from(u16::from_le_bytes([image[at], image[at + 1]]));
    let (table, size, count) = (word(0x20) as usize, half(0x36), half(0x38));
    let segments = (0..count).map(|i| table + i * size);
    let loads = segments.filter(|at| image[*at..*at + 4] == [1, 0, 0, 0]);
    let end = loads.map(|at| word(at + 16) + word(at + 40)).max();
    (word(0x18), end.expect("a segment"))
}

/// The address of a line of the trace: `I  04001000,3`, ` L 1ffeffe7e8,8`.
fn address(line: &str) -> Option<u64> {
    let (at, _) = line.get(3..)?.split_once(',')?;
    u64::from_str_radix(at, 16).ok()
}

/// Keep what belongs to the image: its base is where its entry point runs.
fn own(log: &str, image: &[u8]) -> (Vec<u64>, Vec<String>) {
    let (entry, end) = extent(image);
    let fetched: std::collections::HashSet<u64> = log
        .lines()
        .filter(|l| l.starts_with("I "))
        .filter_map(address)
        .collect();
    let base = BASES.iter().find(|b| fetched.contains(&(*b + entry)));
    let base = *base.expect("the entry point of the image in the trace");
    let (mut instructions, mut data, mut mine) = (Vec::new(), Vec::new(), false);
    for line in log.lines() {
        let Some(at) = address(line) else { continue };
        if line.starts_with("I ") {
            mine = (base..base + end).contains(&at);
            if mine {
                instructions.push(at);
            }
        } else if mine && [" L", " S", " M"].iter().any(|k| line.starts_with(k)) {
            data.push(line.to_string());
        }
    }
    (instructions, data)
}

fn trace(dir: &Path, name: &str, secret: &str) -> Trace {
    let out = Command::new("valgrind")
        .args(["--tool=lackey", "--trace-mem=yes", "--log-file=trace"])
        .args([&format!("./{name}"), secret])
        .current_dir(dir)
        .output()
        .expect("start valgrind");
    assert!(out.status.success(), "{name} {secret}: {:?}", out.status);
    let log = std::fs::read_to_string(dir.join("trace")).expect("the trace");
    let image = std::fs::read(dir.join(name)).expect("the image");
    let (instructions, data) = own(&log, &image);
    // A trace with nothing in it would compare equal.
    assert!(instructions.len() > 100 && !data.is_empty(), "{name}");
    let text = String::from_utf8(out.stdout).expect("a number");
    Trace {
        value: text.lines().next().expect("a value").to_string(),
        instructions,
        data,
    }
}

/// The two values, and what a reader of the time can see: `addresses` or `instructions`.
fn seen(set: &str, name: &str) -> (String, Vec<&'static str>) {
    let dir = tempfile::tempdir().expect("a folder");
    let built = build(set, name, dir.path());
    let why = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success(), "{set}/{name}: {why}");
    let [one, two] = ["1", "9"].map(|secret| trace(dir.path(), name, secret));
    let mut shown = Vec::new();
    if one.instructions != two.instructions {
        shown.push("instructions");
    }
    // Another way through the program reads other addresses too, so only the first word counts.
    if shown.is_empty() && one.data != two.data {
        shown.push("addresses");
    }
    (format!("{} {}", one.value, two.value), shown)
}

/// Each program of `table` shows nothing, and its twin shows what the table says.
pub fn gate(table: &BTreeMap<String, String>) {
    if Command::new("valgrind").arg("--version").output().is_err() {
        let (what, why) = ("loop_rules: the time gate", "valgrind is not installed");
        skipped_because(what, why, Absent::OptionalInput, enforce_real_backend());
        return;
    }
    let timed = names("right")
        .into_iter()
        .filter(|n| n.starts_with("time_"));
    assert!(timed.eq(table.keys().cloned()), "a program with no row");
    for (name, row) in table {
        let (values, differs) = row.split_once('\t').expect("two cells");
        assert_eq!(seen("right", name), (values.to_string(), vec![]), "{name}");
        let twin = (values.to_string(), vec![differs]);
        assert_eq!(seen("wrong", name), twin, "the twin of {name}");
    }
}
