// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std functions that read entry `i` of a list behind a handle: an index
//! inside gives the entry, an index outside is the bounds stop of a fixed array
//! (exit status 77), and nothing is read.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

/// Module, function, and the byte offsets of the list address and of its length
/// in the record of the handle.
const LISTS: [(&str, &str, i64, i64); 7] = [
    ("http", "http_header_name", 32, 48),
    ("http", "http_header_value", 40, 48),
    ("json", "jv_arr_get", 80, 88),
    ("json", "jv_tbl_key", 104, 120),
    ("json", "jv_tbl_val", 112, 120),
    ("toml", "tv_arr_get", 48, 56),
    ("fs", "dir_vec_get", 0, 8),
];

/// The list holds 40, 41 and 42; the block behind it goes on with 43.
fn program(module: &str, function: &str, list: i64, length: i64, index: i64) -> String {
    format!(
        "import std.{module};\n\n\
         fn at(h: i64, i: i64) -> i64 {{\n    return {function}(h, i);\n}}\n\n\
         fn main() -> i64 {{\n    let h: i64 = __mind_alloc(256);\n    \
         let block: i64 = __mind_alloc(64);\n    let mut k: i64 = 0;\n    \
         while k < 8 {{\n        __mind_store_i64(block + k * 8, 39 + k);\n        k = k + 1;\n    }}\n    \
         __mind_store_i64(h + {list}, block + 8);\n    __mind_store_i64(h + {length}, 3);\n    \
         return at(h, {index});\n}}\n"
    )
}

#[test]
fn an_index_outside_a_std_list_stops() {
    let mindc = common::require_mindc();
    let dir = common::scratch_dir("std_list_index_run");
    let mut wrong = Vec::new();
    for (module, function, list, length) in LISTS {
        for (index, want) in [(0, 40), (2, 42), (3, 77), (-1, 77), (i64::MAX, 77)] {
            let (src, exe) = (dir.join("p.mind"), dir.join("p.bin"));
            let _ = std::fs::remove_file(&exe);
            std::fs::write(&src, program(module, function, list, length, index)).unwrap();
            let built = Command::new(&mindc)
                .args(["build", "--backend=mlir", "--emit=binary"])
                .arg(format!("--out={}", exe.display()))
                .arg(&src)
                .current_dir(env!("CARGO_MANIFEST_DIR"))
                .output()
                .expect("run mindc");
            assert!(built.status.success(), "{function}: {built:?}");
            let got = Command::new(&exe).output().expect("run").status.code();
            if got != Some(want) {
                wrong.push(format!("{function}({index}): {got:?}, want {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
