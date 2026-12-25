// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A binding that hides an older name also hides what was known about its type.
//!
//! `let p = P {..}; for p in v { p.z }` reads `z` at the offset it has in the
//! element of `v`. When the type of the new name is not known, the build
//! refuses (E6009). After the scope the older name is known again.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::Command;

const PRE: &str = "struct P { a: i64, z: i64 }\nstruct Q { z: i64, b: i64 }\n\
struct A { v: i64 }\nstruct R { i: A, n: i64 }\nstruct W { length: i64 }\n\
struct C { n: i64 }\nfn c_push(s: C, x: i64) -> i64 { return s.n + x; }\n\
fn pair() -> (Q, i64) { return (Q { z: 1, b: 20 }, 1); }\n\
fn mk() -> (R, i64) { return (R { i: A { v: 1 }, n: 3 }, 0); }\n";
const OP: &str = "let p = P { a: 9, z: 50 };\n";
const OR: &str = "let p = R { i: A { v: 9 }, n: 7 };\n";
const NEW_R: &str = "R { i: A { v: 1 }, n: 3 }";

fn build(name: &str, main: &str) -> Option<(Option<i32>, String)> {
    let dir = common::scratch_dir(name);
    std::fs::write(
        dir.join("Mind.toml"),
        "[package]\nname = \"sb\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\noutput = \"sb\"\ntarget = \"cpu\"\n\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"main.mind\"]\n",
    )
    .expect("write Mind.toml");
    std::fs::write(dir.join("main.mind"), format!("{PRE}{main}")).expect("write main.mind");
    let out = Command::new(common::mindc_bin())
        .args(["build", "--backend", "mlir"])
        .current_dir(&dir)
        .output()
        .expect("run mindc build");
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() && text.contains("E6009") {
        return Some((None, text));
    }
    if !common::gate::compiled(name, &out) {
        return None;
    }
    let run = Command::new("timeout")
        .arg("20")
        .arg(dir.join("target").join("debug").join("sb"))
        .output()
        .expect("run the built executable");
    Some((run.status.code(), text))
}

fn runs(name: &str, body: &str, want: i32) {
    if let Some((code, text)) = build(name, &format!("fn main() -> i64 {{\n{body}}}\n")) {
        assert_eq!(code, Some(want), "{name}: {text}");
    }
}

fn refused(name: &str, body: &str) {
    if let Some((code, text)) = build(name, &format!("fn main() -> i64 {{\n{body}}}\n")) {
        assert_eq!(code, None, "{name}: built and ran");
        assert!(text.contains("E6009"), "{name}: {text}");
    }
}

#[test]
fn a_loop_name_takes_the_layout_of_the_element() {
    runs(
        "sb_each",
        &format!("{OP}let v = [Q {{ z: 1, b: 20 }}];\nfor p in v {{ return p.z; }}\nreturn 99;\n"),
        1,
    );
    runs(
        "sb_each_annotated",
        &format!(
            "{OP}let v: array<Q> = [Q {{ z: 1, b: 20 }}];\nfor p in v {{ return p.z; }}\nreturn 99;\n"
        ),
        1,
    );
}

#[test]
fn a_range_name_has_no_layout() {
    refused(
        "sb_range",
        &format!("{OP}for p in 0..1 {{ return p.z; }}\nreturn 99;\n"),
    );
}

#[test]
fn a_tuple_let_and_a_match_name_end_the_older_layout() {
    runs(
        "sb_tuple_call",
        &format!("{OP}let (p, k) = pair();\nreturn p.z + k - 1;\n"),
        1,
    );
    runs(
        "sb_match",
        &format!("{OP}let q = Q {{ z: 1, b: 20 }};\nmatch q {{ p => return p.z, }}\n"),
        1,
    );
}

#[test]
fn a_hidden_array_is_no_array_any_more() {
    runs(
        "sb_match_kind",
        "let a: array<i64> = [4, 5, 6];\nlet w = W { length: 1 };\nmatch w { a => return a.length, }\n",
        1,
    );
    runs(
        "sb_loop_push",
        "let v: array<i64> = [];\nlet ws: array<C> = [C { n: 1 }];\nfor v in ws { v.push(40); return v.n; }\nreturn 99;\n",
        1,
    );
    runs(
        "sb_match_push",
        "let v: array<i64> = [];\nlet w = C { n: 1 };\nmatch w { v => { v.push(40); }, }\nreturn w.n;\n",
        1,
    );
}

#[test]
fn the_older_name_is_known_again_after_the_scope() {
    runs(
        "sb_block",
        &format!(
            "{OP}let mut r = 0;\nif p.a == 9 {{ let p = Q {{ z: 1, b: 20 }}; r = p.z; }}\nreturn r * 100 + p.z;\n"
        ),
        150,
    );
    runs(
        "sb_bounds",
        &format!("{OP}let mut t = 0;\nfor p in p.z..52 {{ t = t + p; }}\nreturn t + p.a;\n"),
        110,
    );
}

#[test]
fn an_element_of_the_same_layout_still_builds() {
    for (name, coll) in [
        ("sb_keep_literal", format!("let v = [{NEW_R}];\n")),
        (
            "sb_keep_annotated",
            format!("let v: array<R> = [{NEW_R}];\n"),
        ),
        ("sb_keep_nested", format!("let w = [[{NEW_R}]];\n")),
    ] {
        let body = if name == "sb_keep_nested" {
            format!("{OR}{coll}for v in w {{ for p in v {{ return p.i.v; }} }}\nreturn 99;\n")
        } else {
            format!("{OR}{coll}for p in v {{ return p.i.v; }}\nreturn 99;\n")
        };
        runs(name, &body, 1);
    }
    runs(
        "sb_keep_tuple_literal",
        &format!("{OR}let (p, k) = ({NEW_R}, 0);\nreturn p.i.v + k;\n"),
        1,
    );
    runs(
        "sb_keep_tuple_call",
        &format!("{OR}let (p, k) = mk();\nreturn p.n + k;\n"),
        3,
    );
    runs(
        "sb_keep_tuple_name",
        &format!("{OR}let t = ({NEW_R}, 0);\nlet (p, k) = t;\nreturn p.n + k;\n"),
        3,
    );
    runs(
        "sb_keep_match",
        &format!("{OR}let q = {NEW_R};\nmatch q {{ p => return p.n, }}\n"),
        3,
    );
}

/// The value of a match that is a branch has the type that every branch has.
#[test]
fn a_match_name_takes_the_one_type_of_every_branch() {
    let new = "let q = Q { z: 1, b: 20 };\n";
    let old = "let p = Q { z: 5, b: 6 };\n";
    for (name, older, value) in [
        ("sb_value_block", old, "{ q }"),
        ("sb_value_if", old, "if true { q } else { q }"),
        ("sb_value_match", old, "match 0 { 0 => q, _ => q }"),
        ("sb_value_if_over", OP, "if true { q } else { q }"),
        ("sb_value_paren", OP, "(q)"),
    ] {
        runs(
            name,
            &format!("{older}{new}match {value} {{ p => return p.z, }}\n"),
            1,
        );
    }
    // Two records at one place: no layout is the right one.
    refused(
        "sb_value_two",
        &format!(
            "{OP}{new}let k = 0;\nmatch if k == 1 {{ q }} else {{ p }} {{ p => return p.z, }}\n"
        ),
    );
    // The same for the loop name over a match of collections.
    runs(
        "sb_each_of_match",
        &format!(
            "{OP}{new}let v = [q];\nfor p in match 0 {{ 0 => v, _ => v }} {{ return p.z; }}\nreturn 99;\n"
        ),
        1,
    );
}
