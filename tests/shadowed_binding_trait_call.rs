// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The trait call check (E2708) reads the type of the binding that the call
//! sees: the innermost one, until its scope ends.

#![cfg(all(unix, feature = "std-surface"))]

mod common;

use std::process::Command;

const PRE: &str = "struct P { a: i64, z: i64 }\nstruct Q { z: i64, b: i64 }\n\
trait G { fn get(self) -> i64 }\nimpl G for P { fn get(self) -> i64 { return self.z; } }\n\
fn mk() -> Q { return Q { z: 1, b: 20 }; }\n";
const OQ: &str = "let p = Q { z: 1, b: 20 };\n";
const NP: &str = "P { a: 9, z: 50 }";

fn check(name: &str, body: &str) -> (bool, String) {
    let dir = common::scratch_dir(name);
    let file = dir.join("main.mind");
    std::fs::write(&file, format!("{PRE}fn main() -> i64 {{\n{body}}}\n")).expect("write");
    let out = Command::new(common::mindc_bin())
        .args(["check", "--no-fmt", "--no-lint"])
        .arg(&file)
        .output()
        .expect("run mindc check");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.success(), text)
}

#[test]
fn a_newer_binding_ends_the_older_type() {
    for (name, body) in [
        (
            "st_each",
            format!(
                "{OQ}let v: array<P> = [{NP}];\nfor p in v {{ return p.get(); }}\nreturn 99;\n"
            ),
        ),
        (
            "st_tuple",
            format!("{OQ}let (p, k) = ({NP}, 1);\nreturn p.get() + k - 1;\n"),
        ),
        (
            "st_match",
            format!("{OQ}let q = {NP};\nmatch q {{ p => return p.get(), }}\n"),
        ),
        (
            "st_block",
            format!(
                "let p = {NP};\nif p.a == 9 {{ let p = mk(); if p.z != 1 {{ return 9; }} }}\nreturn p.get();\n"
            ),
        ),
    ] {
        let (ok, text) = check(name, &body);
        assert!(ok, "{name}: {text}");
    }
}

#[test]
fn a_receiver_without_the_method_stays_refused() {
    for (name, body) in [
        ("st_self", format!("{OQ}let p = p;\nreturn p.get();\n")),
        (
            "st_alias",
            format!("let p = {NP};\nlet q = mk();\nlet p = q;\nreturn p.get();\n"),
        ),
        ("st_call", format!("{OQ}let p = mk();\nreturn p.get();\n")),
        (
            "st_outer",
            format!(
                "{OQ}if p.z == 1 {{ let p = {NP}; if p.a != 9 {{ return 9; }} }}\nreturn p.get();\n"
            ),
        ),
    ] {
        let (ok, text) = check(name, &body);
        assert!(!ok && text.contains("E2708"), "{name}: {text}");
    }
}
