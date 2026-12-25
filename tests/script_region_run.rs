// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a `region { .. }` in the statements of a script assigns has its value after the region, as
//! in the body of a function.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test script_region_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

use std::process::Command;

mod common;
use common::{gate, require_mindc, scratch_dir};

/// What the MLIR executable of the file `text` writes, or `None` where the host has no MLIR tools.
fn printed(stem: &str, text: &str) -> Option<String> {
    let dir = scratch_dir("script_region").join(stem);
    std::fs::create_dir_all(&dir).expect("a folder");
    std::fs::write(dir.join("p.mind"), text).expect("write the program");
    let exe = dir.join("p.bin");
    let _ = std::fs::remove_file(&exe);
    let out = Command::new(require_mindc())
        .args(["build", "p.mind", "--backend", "mlir", "--emit=binary"])
        .arg("--no-cache")
        .arg(format!("--out={}", exe.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled(&format!("script_region::{stem}"), &out) {
        return None;
    }
    let ran = Command::new(&exe).output().expect("run the executable");
    let words = String::from_utf8(ran.stdout).expect("text output");
    Some(words.split_whitespace().collect::<Vec<_>>().join(" "))
}

#[test]
fn a_region_in_a_script_hands_over_what_it_assigns() {
    let rows = [
        ("one", "region { r = 7; }\nprint(r);", "7"),
        ("two_read_one", "region { r = 7; t = 2; }\nprint(r);", "7"),
        ("nested", "region { region { r = 7; } }\nprint(r);", "7"),
        (
            "branch",
            "region { if t == 0 { r = 7; } else { r = 1; } }\nprint(r);",
            "7",
        ),
        (
            "loop",
            "region { for i in 0..3 { r = r + 2; } }\nprint(r + 1);",
            "7",
        ),
        (
            "twice",
            "region { r = 3; }\nregion { r = r + 4; }\nprint(r);",
            "7",
        ),
        (
            "read_by_a_region",
            "region { r = 7; }\nregion { t = r + 1; }\nprint(t + r);",
            "15",
        ),
        ("nothing", "region { let s = 7; }\nprint(r);", "0"),
    ];
    for (stem, text, right) in rows {
        let script = format!("let mut r = 0;\nlet mut t = 0;\n{text}\n");
        let main = format!("fn main() {{\n{script}}}\n");
        for (kind, program) in [("script", &script), ("main", &main)] {
            if let Some(out) = printed(&format!("{kind}_{stem}"), program) {
                assert_eq!(out, right, "{kind} {stem}:\n{program}");
            }
        }
    }
}
