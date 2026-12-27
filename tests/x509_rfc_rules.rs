// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The MIND rule programs of `std.x509` (`tests/x509_*_rules.mind`), built with
//! the MLIR back end and run. Each exit status is the first rule that fails.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

fn rules_hold(name: &str, source: &str) {
    let dir = common::scratch_dir(name);
    std::fs::create_dir_all(&dir).expect("create project dir");
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\
         output = \"p\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\n\
         sources = [\"main.mind\"]\n",
    )
    .expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), source).expect("write main.mind");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !common::gate::compiled(name, &out) {
        return;
    }
    let run = Command::new(dir.join("target").join("debug").join("p"))
        .output()
        .expect("run the built executable");
    let failing = String::from_utf8_lossy(&run.stdout);
    assert_eq!(run.status.code(), Some(0), "failing rules: {failing}");
}

#[test]
fn time_name_and_extension_rules_hold() {
    rules_hold("x509_rfc_rules", include_str!("x509_rfc_rules.mind"));
}

#[test]
fn certificate_rules_hold() {
    rules_hold("x509_cert_rules", include_str!("x509_cert_rules.mind"));
}

#[test]
fn bag_rules_hold() {
    rules_hold("x509_bag_rules", include_str!("x509_bag_rules.mind"));
}
