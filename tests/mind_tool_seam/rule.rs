// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The first tool gives the findings of its Rust rule, and a mutant does not.

// A shell script stands in as an image here.
#![cfg(unix)]

use super::support::{ROOT, alone, row};
#[cfg(feature = "cross-module-imports")]
use super::support::{build_stored, tool_source};
use libmind::build::native_bridge::tool::{TRAILING_WHITESPACE, Tool};
use libmind::lint::mind_twin::compare;
use libmind::lint::rules::trailing_whitespace::findings;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Every tracked `.mind` file that is UTF-8 (`mindc check` reads no other).
fn repository() -> Vec<(PathBuf, String)> {
    let out = Command::new("git")
        .args(["ls-files", "-z", "--", "*.mind"])
        .current_dir(ROOT)
        .output()
        .expect("git ls-files");
    assert!(out.status.success());
    let names = String::from_utf8(out.stdout).expect("UTF-8 names");
    let all: Vec<&str> = names.split('\0').filter(|n| !n.is_empty()).collect();
    let read: Vec<(PathBuf, String)> = all
        .iter()
        .map(|n| (PathBuf::from(n), Path::new(ROOT).join(n)))
        .filter_map(|(n, p)| Some((n, String::from_utf8(std::fs::read(p).ok()?).ok()?)))
        .collect();
    assert!(read.len() >= 1600, "{} files", read.len());
    assert!(
        all.len() - read.len() <= 10,
        "{} unread",
        all.len() - read.len()
    );
    read
}

/// 2,000 files from a fixed seed (xorshift), and the edge shapes by hand.
fn generated() -> Vec<(PathBuf, String)> {
    const PARTS: [&str; 16] = [
        " ",
        "\t",
        "\n",
        "\r\n",
        "  \n",
        "\t \r\n",
        " \t\n",
        "\n\n",
        "a",
        "é",
        "\u{a0}",
        "\u{2028}",
        "\0",
        "\u{b}",
        "let x = 1;",
        "// ü ",
    ];
    let mut state = 0x2026_1222_u64;
    let mut next = |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    let mut files: Vec<String> = (0..2000)
        .map(|_| (0..next(300)).map(|_| PARTS[next(16)]).collect())
        .collect();
    let long = "x".repeat(1 << 20);
    let blank = " \t".repeat(1 << 19);
    files.extend(["", " ", "\n", "\r\n", " \r", "a \r\n", "a \n\n", "\t"].map(String::from));
    files.extend([
        format!("{long}{blank}"),
        format!("{blank}{long}\n{blank}\n"),
    ]);
    let named = files.into_iter().enumerate();
    named
        .map(|(i, text)| (PathBuf::from(format!("dir é/{i}.mind")), text))
        .collect()
}

fn count(files: &[(PathBuf, String)]) -> usize {
    files.iter().map(|(p, s)| findings(s, p).len()).sum()
}

/// Findings that each mutant below changes: a line feed in the upper half of a word of 8 bytes,
/// tabs, and a last line with no line feed.
#[cfg(feature = "cross-module-imports")]
const DIRTY: &str = "12345 \nabcdefgh \t\nend \t";

#[test]
fn the_mind_rule_gives_the_findings_of_the_rust_rule_and_a_mutant_does_not() {
    let _alone = alone();
    let (repository, generated) = (repository(), generated());
    // Positive controls: there is something to find in each set.
    let found = (count(&repository), count(&generated));
    assert!(found.0 > 0 && found.1 > 20_000, "{found:?}");
    // The record has one range, so the range of the fix must be the range of the finding.
    for (path, source) in repository.iter().chain(&generated) {
        for d in findings(source, path) {
            let fix = d.auto_fix.expect("a fix").range;
            assert_eq!(fix, d.span.start..d.span.end, "{}", path.display());
        }
    }
    compare(&TRAILING_WHITESPACE, &repository).expect("the repository");
    compare(&TRAILING_WHITESPACE, &generated).expect("the generated files");
    compare(&TRAILING_WHITESPACE, &generated[..0]).expect("no file");
    for one in &generated[..50] {
        compare(&TRAILING_WHITESPACE, std::slice::from_ref(one)).expect("one file");
    }
    #[cfg(feature = "cross-module-imports")]
    each_mutant_differs(&generated);
}

// A `mindc` without this feature cannot build a stored image.
#[cfg(feature = "cross-module-imports")]
fn each_mutant_differs(generated: &[(PathBuf, String)]) {
    let source = tool_source("trailing_whitespace.mind");
    for (right, wrong) in [
        ("c != 32 && c != 9", "c != 32"),
        ("i = i + 4;", "i = i + 5;"),
        ("end_line(src, line, len, file, out)", "0"),
        ("remove trailing spaces/tabs", "remove trailing spaces/Tabs"),
    ] {
        assert_eq!(source.matches(right).count(), 1, "{right}");
        let image = build_stored(&source.replace(right, wrong));
        let manifest = row("mutant.elf", &image);
        let mutant = Tool {
            file: "mutant.elf",
            image: &image,
            manifest: &manifest,
            ..TRAILING_WHITESPACE
        };
        let err = compare(&mutant, generated).expect_err(wrong);
        assert!(err.contains("differs from its Rust rule"), "{err}");
        // Each file counts, not only the first one.
        let two = [("clean.mind", "a\n"), ("dirty.mind", DIRTY)];
        compare(&mutant, &two).expect_err(wrong);
    }
}

#[test]
fn the_right_findings_with_another_verdict_are_a_difference() {
    let _alone = alone();
    let zero = "\\0".repeat(8);
    let verdict = |status: u8| {
        let say = format!("printf 'MINDANS1{zero}\\{status:03o}{}'", &zero[2..]);
        let image = format!("#!/bin/sh\ncat >/dev/null; {say}\n");
        let manifest = row("script", image.as_bytes());
        let tool = Tool {
            file: "script",
            image: image.as_bytes(),
            manifest: &manifest,
            ..TRAILING_WHITESPACE
        };
        compare(&tool, &[("clean.mind", "a\n")])
    };
    verdict(0).expect("no finding, as the Rust rule");
    let err = verdict(1).expect_err("the verdict 1");
    assert!(err.contains("status 1, 0 bytes against 0"), "{err}");
}
