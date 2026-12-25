// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Both formatters on each program of the row tables. The tracked files alone do not hold every
//! form of the language, so a form that one parser learns alone shows here.

use super::support::{ROOT, alone};
use libmind::build::native_bridge::tool::FMT;
use std::collections::BTreeSet;
use std::path::Path;

/// Each text with a function in a column of a table below `dir`.
fn programs(dir: &Path, all: &mut BTreeSet<String>) {
    for entry in std::fs::read_dir(dir).expect("a folder") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            programs(&path, all);
        } else if path.extension().is_some_and(|end| end == "tsv") {
            let table = std::fs::read(&path).expect("a table");
            let table = String::from_utf8_lossy(&table);
            let rows = table.lines().filter(|row| !row.starts_with('#'));
            let texts = rows.flat_map(|row| row.split('\t'));
            let texts = texts.filter(|text| text.contains("fn ") && text.contains('{'));
            all.extend(texts.map(|text| text.replace("\\n", "\n") + "\n"));
        }
    }
}

/// The tool gets the files itself, in one start: `mindc fmt` would give a run with the form of
/// `a_return_keeps_its_value_on_a_later_line` to the formatter in Rust.
#[test]
fn both_formatters_write_the_same_for_each_program_of_the_tables() {
    let _alone = alone();
    // Some rows are as deep as the parser allows.
    let deep = std::thread::Builder::new().stack_size(512 << 20);
    let run = deep.spawn(compare_the_tables).expect("a thread");
    run.join().expect("the comparison");
}

fn compare_the_tables() {
    let mut all = BTreeSet::new();
    programs(
        &Path::new(ROOT).join("examples/mindc_mind/testdata"),
        &mut all,
    );
    assert!(all.len() > 4_000, "positive control: {}", all.len());
    let dir = tempfile::tempdir().expect("tempdir");
    let mut names = Vec::new();
    let put = |(k, text): (usize, &String)| {
        let path = dir.path().join(format!("{k}.mind"));
        std::fs::write(&path, text).expect("write");
        names.extend_from_slice(path.as_os_str().as_encoded_bytes());
        names.push(0);
        path
    };
    let paths: Vec<_> = all.iter().enumerate().map(put).collect();
    let args = ["--indent_width=4".into(), "--names-stdin".into()];
    // Status 1: some rows are no program.
    let (code, _, _) = FMT.filter(&args, &names).expect("the tool runs");
    assert_eq!(code, 1);
    let (mut written, mut other) = (0, Vec::new());
    for (path, text) in paths.iter().zip(&all) {
        // A text that a formatter refuses stays as it is.
        let rust = libmind::fmt::format_source(text, &Default::default());
        let rust = rust.unwrap_or_else(|_| text.clone());
        let mind = std::fs::read_to_string(path).expect("read");
        written += usize::from(mind != *text);
        if mind != rust {
            other.push(text);
        }
    }
    assert!(written > 3_000, "positive control: {written}");
    // The one form that the parser in MIND does not read yet. Repair tools/front, do not raise the
    // number.
    let ends_a_line = |rest: &str| rest.trim_start_matches(' ').starts_with(['\n', '/']);
    let is_known = |text: &&&String| text.split("return").skip(1).any(ends_a_line);
    let new: Vec<_> = other.iter().filter(|text| !is_known(text)).collect();
    assert_eq!(new, Vec::<&&String>::new());
    assert!(other.len() <= 15, "{}: {other:?}", other.len());
}
