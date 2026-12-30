// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A program that 0.10.8 took keeps what it had there. The programs with a value stand in
//! `names_kept_from_0108_run/rows.txt`.
//!
//! A mutant that turns the test red: `differing` that gives nothing.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{both, gives, lacks, warned};

const ROWS: &str = include_str!("names_kept_from_0108_run/rows.txt");

/// Judge the rows whose name starts with `part`, all of them, and give the faults together.
fn rows(part: &str, count: usize) {
    let judge = |section: &str| {
        let (head, program) = section.split_once('\n').expect("a head and a program");
        let mut texts = program.split("\n--- ");
        let main = format!("{}\n", texts.next().unwrap_or_default());
        let files: Vec<_> = texts.filter_map(|text| text.split_once('\n')).collect();
        let head: Vec<&str> = head.split(" |").map(str::trim).collect();
        let [name, value, native, said] = head[..] else {
            panic!("a row has four parts: {head:?}");
        };
        match native {
            "built" => both(name, &main, &files, value),
            "any" => gives(name, &main, &files, value),
            key => lacks(name, &main, &files, value, key),
        }
        let code = if said.is_empty() { "" } else { "private_item" };
        warned(name, &main, &files, code, said);
    };
    let text = ROWS.replace("\n# ", "\n=== # ");
    let all = text.split("\n=== ").skip(1);
    let all: Vec<&str> = all.filter(|row| row.starts_with(part)).collect();
    assert_eq!(all.len(), count, "the rows of {part}");
    let run = |row: &&str| {
        let judged = std::panic::catch_unwind(|| judge(row));
        let fault = judged.err()?;
        Some(fault.downcast_ref::<String>().cloned().unwrap_or_default())
    };
    let faults: Vec<String> = all.iter().filter_map(run).collect();
    let list = faults.join("\n");
    assert!(faults.is_empty(), "{} of {count}:\n{list}", faults.len());
}

#[test]
fn a_list_and_a_number_have_their_own_function() {
    rows("list_", 4);
    rows("number_and_list", 1);
    rows("text_and_number", 1);
    rows("element_and_number", 1);
}
