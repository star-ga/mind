// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Starts the programs of the row test (docs/native-loop-table.md): each one gives the same output
//! and the same status with and without `// mind: native_opt = full`, for each argument that its
//! first line names. The rule itself is in examples/mindc_mind/nb_loop_test*.mind. A `direct_*`
//! program has a form that the check in front of the back end refuses, so it is not built here.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs, process};

const FULL: &str = "// mind: native_opt = full\n";

fn run(dir: &Path, text: &str, args: &str) -> Vec<(Option<i32>, Vec<u8>)> {
    let (source, image) = (dir.join("p.mind"), dir.join("p"));
    fs::write(&source, text).expect("write the program");
    let made = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["build", "--backend", "native", "--release", "--emit=binary"])
        .arg(format!("--out={}", image.display()))
        .arg(&source)
        .current_dir(dir)
        .output()
        .expect("start mindc");
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let one = |a: &str| {
        let out = Command::new(&image).arg(a).output().expect("run it");
        (out.status.code(), out.stdout)
    };
    args.split_whitespace().map(one).collect()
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
    let dir = env::temp_dir().join(format!("native_row_test_{}", process::id()));
    fs::create_dir_all(&dir).expect("a folder");
    for file in files {
        let text = fs::read_to_string(&file).expect("read the program");
        let args = text
            .lines()
            .next()
            .and_then(|l| l.strip_prefix("// args: "));
        let args = args.expect("a first line `// args: ..`");
        let plain = run(&dir, &text, args);
        assert_eq!(plain, run(&dir, &format!("{FULL}{text}"), args), "{file:?}");
    }
    fs::remove_dir_all(&dir).expect("remove the folder");
}
