// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Starts the programs of the row test (docs/native-loop-table.md): each one gives the same output
//! and the same status with and without `// mind: native_opt = full`, for each argument that its
//! first line names, or for 0. The rule itself is in examples/mindc_mind/nb_loop_test*.mind. A program with a
//! form that the check in front of the back end refuses is refused in both forms; the direct way of
//! the native compiler takes it (native_lane_value_shapes_smoke.py). A `direct_*` program runs that
//! way only.
#![cfg(all(feature = "std-surface", target_os = "linux", target_arch = "x86_64"))]

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const FULL: &str = "// mind: native_opt = full\n";

/// How many of the programs `mindc build` takes. It only goes up.
const BUILT: usize = 61;

/// The status and the output for each argument, or `None` where the program has a named refusal.
fn run(dir: &Path, text: &str, args: &str) -> Option<Vec<(Option<i32>, Vec<u8>)>> {
    let (source, image) = (dir.join("p.mind"), dir.join("p"));
    fs::write(&source, text).expect("write the program");
    let made = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["build", "--backend", "native", "--release", "--emit=binary"])
        .arg(format!("--out={}", image.display()))
        .arg(&source)
        .current_dir(dir)
        .output()
        .expect("start mindc");
    let said = String::from_utf8_lossy(&made.stderr);
    if made.status.code() == Some(3) && said.contains("error[backend-native]") {
        return None;
    }
    assert!(made.status.success(), "{said}");
    let one = |a: &str| {
        let out = Command::new(&image).arg(a).output().expect("run it");
        (out.status.code(), out.stdout)
    };
    Some(args.split_whitespace().map(one).collect())
}

#[test]
fn the_rule_changes_no_output_and_no_status() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let folder = root.join("examples/mindc_mind/testdata/native_row_test");
    let entries = fs::read_dir(folder).expect("the programs");
    let mut files: Vec<PathBuf> = entries.map(|e| e.expect("an entry").path()).collect();
    let name = |p: &PathBuf| p.file_name().unwrap().to_string_lossy().into_owned();
    files.retain(|p| !name(p).starts_with("direct_"));
    files.sort();
    assert!(files.len() >= 29, "{} programs", files.len());
    let dir = common::scratch_dir("native_row_test");
    let mut built = 0;
    for file in files {
        let text = fs::read_to_string(&file).expect("read the program");
        let args = text
            .lines()
            .next()
            .and_then(|l| l.strip_prefix("// args: "));
        let args = args.unwrap_or("0");
        let plain = run(&dir, &text, args);
        assert_eq!(plain, run(&dir, &format!("{FULL}{text}"), args), "{file:?}");
        built += usize::from(plain.is_some());
    }
    assert!(built >= BUILT, "{built} programs built, {BUILT} before");
    fs::remove_dir_all(&dir).expect("remove the folder");
}
