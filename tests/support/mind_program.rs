// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc build` one test program into a scratch directory.

use std::path::PathBuf;
use std::process::Command;

/// The executable of `source`, built with `--backend mlir` and `extra`; `None`
/// when the build backend is a gap the shared gate allows to skip.
pub fn build(name: &str, source: &str, extra: &[&str]) -> Option<PathBuf> {
    let dir = crate::common::scratch_dir(&format!("mind_program_{name}"));
    let manifest = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\
         output = \"{name}\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\n\
         sources = [\"main.mind\"]\n"
    );
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), source).expect("write main.mind");
    let out = Command::new(crate::common::mindc_bin())
        .args(["build", "--backend", "mlir", "--emit=binary"])
        .args(extra)
        .arg(format!("--out={}", dir.join(name).display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    crate::common::gate::compiled(name, &out).then(|| dir.join(name))
}

/// Run a rules program: it writes `ran <cases> bad <first failing id>`.
// Several test programs share this file, and not each one calls it.
#[allow(dead_code)]
pub fn rules(name: &str, source: &str, cases: usize) {
    let Some(exe) = build(name, source, &[]) else {
        return;
    };
    let out = Command::new(exe).output().expect("run the rules program");
    assert!(out.status.success(), "{name}: {:?}", out.status);
    assert_eq!(
        String::from_utf8_lossy(&out.stdout),
        format!("ran {cases} bad 0\n"),
        "{name}: cases run and the first id that failed"
    );
}
