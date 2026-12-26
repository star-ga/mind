// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `tests/x509_rfc_rules.mind`: the RFC 5280 and RFC 6125 rules of std for
//! times, names and extensions, built with the MLIR back end and run. Its exit
//! status is the number of the first rule that does not hold.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

#[test]
fn time_name_and_extension_rules_hold() {
    let dir = common::scratch_dir("x509_rfc_rules");
    std::fs::create_dir_all(&dir).expect("create project dir");
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\
         output = \"p\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\n\
         sources = [\"main.mind\"]\n",
    )
    .expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), include_str!("x509_rfc_rules.mind"))
        .expect("write main.mind");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !common::gate::compiled("x509_rfc_rules", &out) {
        return;
    }
    let run = Command::new(dir.join("target").join("debug").join("p"))
        .output()
        .expect("run the built executable");
    assert_eq!(run.status.code(), Some(0), "first failing rule");
}
