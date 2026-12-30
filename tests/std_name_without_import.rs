// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A call of a function of std without its import is refused, and the report names the import.
//!
//! Mutants that turn this red: the module that holds a part in place of the one that gives it on; the
//! import also for a name that std has not.
//!
//! Gate: `cargo test --no-default-features --features "std-surface cross-module-imports"
//!        --test std_name_without_import`

#![cfg(feature = "cross-module-imports")]

mod common;

use std::process::Command;

/// What `mindc check` says about `imports` and a `main` that calls `call`.
fn said(row: usize, imports: &str, call: &str) -> (bool, String) {
    let dir = common::scratch_dir("std_name_without_import");
    let file = dir.join(format!("m{row}.mind"));
    let text = format!("{imports}fn main() -> i64 {{\n    let r = {call};\n    return 0;\n}}\n");
    std::fs::write(&file, text).expect("write the program");
    let mut check = Command::new(common::require_mindc());
    let out = check.arg("check").arg(&file).output().expect("spawn mindc");
    let said = String::from_utf8_lossy(&out.stdout).into_owned();
    let said = said + &String::from_utf8_lossy(&out.stderr);
    (out.status.success(), said)
}

#[test]
fn the_report_names_the_import() {
    let rows = [
        (
            "import std.string;\n",
            "string_from_f64(1.5)",
            "std.string_f64",
        ),
        (
            "import std.fs;\n",
            "write_text(\"a\", \"b\")",
            "std.fs_text",
        ),
        ("", "read_dir(0)", "std.fs"),
        ("", "big_from_i64(3)", "std.bignum"),
    ];
    for (row, (imports, call, module)) in rows.into_iter().enumerate() {
        let (right, report) = said(row, imports, call);
        assert!(!right && report.contains("E2003"), "{call}: {report}");
        let import = format!("std has this function, write `import {module};`");
        assert!(report.contains(&import), "{call}: {report}");
        let own = format!("{imports}import {module};\n");
        let (right, report) = said(row, &own, call);
        assert!(right, "{call} with the import: {report}");
    }
    let (right, report) = said(9, "", "no_function_of_std(1)");
    assert!(!right && !report.contains("import std"), "{report}");
}
