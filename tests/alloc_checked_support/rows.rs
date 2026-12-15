// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rows of the class `alloc_or_trap` (ALLOC-CHECKED, 0.10.6), a part of
//! `tests/alloc_checked_sites.rs`: which corpus modules change their mic@3 bytes.

use super::common::{self, mindc_bin};
use libmind::ir::Instr;
use libmind::ir::compact::v3::{emit_mic3, parse_mic3};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

/// The module as it was before ALLOC-CHECKED: the record allocator under its old name.
pub fn rename_back(instrs: &mut [Instr]) {
    for i in instrs {
        match i {
            Instr::Call { name, .. } if name == "__mind_alloc_checked" => {
                *name = "__mind_alloc".into()
            }
            Instr::FnDef { body, .. } | Instr::Region { body, .. } => rename_back(body),
            Instr::While {
                cond_instrs, body, ..
            } => {
                for b in [cond_instrs, body] {
                    rename_back(b);
                }
            }
            Instr::If {
                cond_instrs,
                then_instrs,
                else_instrs,
                ..
            } => {
                for b in [cond_instrs, then_instrs, else_instrs] {
                    rename_back(b);
                }
            }
            _ => {}
        }
    }
}

/// Rows: path, old sha256 (bdf1bea2 + ALLOC + STRLIT), new sha256, class.
const ROWS: &str = include_str!("../fixtures/alloc_checked_rows_0106.tsv");

fn sha256(bytes: &[u8]) -> String {
    let mut c = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    c.stdin.take().unwrap().write_all(bytes).unwrap();
    let o = c.wait_with_output().unwrap();
    String::from_utf8(o.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_string()
}

/// A corpus module keeps its mic@3 bytes, unless it has a record site (class `alloc_or_trap`):
/// then it differs ONLY by the callee name (renaming `__mind_alloc_checked` back gives the old bytes).
#[test]
fn alloc_or_trap_rows_are_exactly_the_modules_with_a_record_site() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = common::scratch_dir("alloc_checked_sites").join("m.mic3");
    let (mut same, mut changed, mut bad) = (0, 0, Vec::new());
    for row in ROWS
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let f: Vec<&str> = row.split('\t').collect();
        let (path, old, new, class) = (f[0], f[1], f[2], f[3]);
        let _ = std::fs::remove_file(&out);
        let st = Command::new(mindc_bin())
            .current_dir(root)
            .args([path, "--emit-mic3", out.to_str().unwrap()])
            .output()
            .unwrap();
        let bytes = std::fs::read(&out)
            .ok()
            .filter(|_| st.status.success())
            .unwrap_or_default();
        let got = if bytes.is_empty() {
            "err".to_string()
        } else {
            sha256(&bytes)
        };
        let site = bytes.windows(20).any(|w| w == b"__mind_alloc_checked");
        if got != new {
            bad.push(format!("{path}: new {got} != row {new}"));
        }
        if class == "same" {
            same += 1;
            if old != new || site {
                bad.push(format!(
                    "{path}: class same, old {old} new {new} site {site}"
                ));
            }
        } else if class == "alloc_or_trap" {
            changed += 1;
            let mut m = parse_mic3(&bytes).expect("parse");
            rename_back(&mut m.instrs);
            let back = sha256(&emit_mic3(&m));
            if !site || old == new || back != old {
                bad.push(format!("{path}: site {site} rename-back {back} old {old}"));
            }
        } else {
            bad.push(format!("{path}: class {class}"));
        }
    }
    let mut corpus = 0;
    let mut listed = |q: &Path| {
        corpus += 1;
        let rel = q.strip_prefix(root).unwrap().to_str().unwrap().to_string();
        if !ROWS
            .lines()
            .any(|l| l.split('\t').next() == Some(rel.as_str()))
        {
            bad.push(format!("{rel}: no row"));
        }
    };
    for e in std::fs::read_dir(root.join("std")).unwrap().flatten() {
        if e.path().extension().is_some_and(|x| x == "mind") {
            listed(&e.path());
        }
    }
    for e in std::fs::read_dir(root.join("examples")).unwrap().flatten() {
        if e.path().join("main.mind").exists() {
            listed(&e.path().join("main.mind"));
        }
    }
    assert!(
        same >= 1 && changed >= 1 && corpus >= 40,
        "controls: same {same} changed {changed} corpus {corpus}"
    );
    assert!(bad.is_empty(), "alloc-checked rows: {bad:#?}");
}
