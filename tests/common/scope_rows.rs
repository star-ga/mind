// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tables of small functions with right values, compiled into one shared library. The operand
//! comes from this process, so no value is known when they are compiled.

use libloading::{Library, Symbol};
use std::path::Path;
use std::process::Command;

pub fn mindc(dir: &Path, args: &[&str]) {
    let out = Command::new(crate::common::require_mindc())
        .current_dir(dir)
        .args(args)
        .output()
        .expect("spawn mindc");
    let log = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "mindc {args:?} failed:\n{log}");
}

/// Compile `decls` with one function for each row "argument, right value, body", call each with
/// its argument and compare all values at once. A row that starts with `//` is a remark.
pub fn values(decls: &str, table: &str) {
    let rows: Vec<Vec<&str>> = table
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with("//"))
        .map(|line| line.splitn(3, ' ').collect())
        .collect();
    let number = |text: &str| text.parse::<i64>().expect("a number");
    let dir = tempfile::tempdir().expect("scratch folder");
    let mut source = decls.to_string();
    for (at, row) in rows.iter().enumerate() {
        source += &format!("pub fn row_{at}(c: i64) -> i64 {{ {} }}\n", row[2]);
    }
    std::fs::write(dir.path().join("rows.mind"), source).expect("write the rows");
    mindc(dir.path(), &["rows.mind", "--emit-shared", "rows.so"]);
    let mut wrong = Vec::new();
    unsafe {
        let lib = Library::new(dir.path().join("rows.so")).expect("load the rows");
        for (at, row) in rows.iter().enumerate() {
            let run: Symbol<unsafe extern "C" fn(i64) -> i64> =
                lib.get(format!("row_{at}").as_bytes()).expect("a row");
            let got = run(number(row[0]));
            if got != number(row[1]) {
                wrong.push(format!("{got}, right {}: {}", row[1], row[2]));
            }
        }
    }
    assert!(!rows.is_empty() && wrong.is_empty(), "{wrong:#?}");
}
