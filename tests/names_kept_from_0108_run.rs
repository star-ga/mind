// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A program that 0.10.8 took keeps what it had there. The programs with a value stand in
//! `names_kept_from_0108_run/rows.txt`.
//!
//! Mutants that turn the test red: `differing` that gives nothing; `import_keeps` that gives `false`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{both, gives, lacks, refused, warned};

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

/// `use pa.S;` is an enum and `import S;` a file: what is no variant is asked of the file. With no
/// such file the call has the refusal of 0.10.8, and `S.R` the one about variants.
#[test]
fn a_file_keeps_its_name_beside_an_enum() {
    rows("file_and_enum_", 6);
    let files = [("pa", "pub enum S { P, Q(i64) }\n")];
    let main =
        |value: &str| format!("use pa.S;\nfn main() -> i64 {{ let s: S = {value}; return 3; }}\n");
    for (row, value, code, said) in [
        (
            "enum_alone_call",
            "S.R(5)",
            "E2003",
            "unsupported call to `R`",
        ),
        (
            "enum_alone_unit",
            "S.R",
            "E2002",
            "unknown variant `R` of imported enum `S`",
        ),
    ] {
        refused(row, &main(value), &files, code, said);
    }
}
