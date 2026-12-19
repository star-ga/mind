// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The uniqueness proof over hand-made images (each source joined by one `\n`).

use super::*;
use crate::build::native_scope::NativeSource;

fn project(files: &[(&str, &str)]) -> (OwnerScope, Vec<Node>) {
    let sources: Vec<NativeSource> = files
        .iter()
        .enumerate()
        .map(|(i, (m, text))| NativeSource {
            module_path: (*m).to_string(),
            path: std::path::PathBuf::from(format!("{m}.mind")),
            source: text.as_bytes().to_vec(),
            is_entry: i == 0,
        })
        .collect();
    let joined = files.iter().map(|(_, t)| *t).collect::<Vec<_>>().join("\n");
    let items = crate::parser::parse(&joined).expect("parse").items;
    (
        OwnerScope::new(&NativeSourceSet::Project { sources }, true),
        items,
    )
}

fn verdict(files: &[(&str, &str)], std: &[(&str, &str)]) -> Result<(), String> {
    let (scope, items) = project(files);
    let parsed: Vec<(&str, Vec<Node>)> = std
        .iter()
        .map(|(m, t)| (*m, crate::parser::parse(t).unwrap().items))
        .collect();
    scope.prove(&items, || {
        Some(parsed.iter().map(|(m, i)| (*m, &i[..])).collect())
    })
}

const MAIN: &str = "fn main() -> i64 {\n    return 0;\n}\n";

#[test]
fn every_duplicate_refuses_with_sorted_owners_in_either_order() {
    let a = "type Other = i64;\ntype Word = i64;\n";
    let z = "type Unit = i64;\nenum Word {\n    A,\n}\n";
    let one = verdict(&[("crate", MAIN), ("crate.a", a), ("crate.z", z)], &[]);
    let two = verdict(&[("crate", MAIN), ("crate.a", z), ("crate.z", a)], &[]);
    let line = one.clone().unwrap_err();
    assert!(line.contains("`Word` (crate.a, crate.z)"), "{line}");
    assert!(line.contains(COLLISION), "{line}");
    assert_eq!(one, two);
}

#[test]
fn transparent_blocks_the_entry_and_the_std_seed_are_in_the_universe() {
    let nested = "module inner {\n    type Word = i64;\n}\n";
    let flat = "type Word = f64;\n";
    let err = verdict(
        &[("crate", MAIN), ("crate.a", nested), ("crate.z", flat)],
        &[],
    );
    assert!(err.unwrap_err().contains("`Word` (crate.a, crate.z)"));
    let entry = format!("type Word = i64;\n{MAIN}");
    let err = verdict(&[("crate", &entry), ("crate.z", flat)], &[]);
    assert!(err.unwrap_err().contains("`Word` (crate, crate.z)"));
    let std = [("json", "struct Value {\n    x: i64,\n}\n")];
    let user = format!("type Value = i64;\n{MAIN}");
    let err = verdict(&[("crate", &user)], &std);
    assert!(err.unwrap_err().contains("`Value` (crate, std.json)"));
}

#[test]
fn unique_names_pass_and_an_imported_struct_keeps_the_old_key() {
    let a = "type Word = i64;\nenum Color {\n    Red,\n}\n";
    assert_eq!(verdict(&[("crate", MAIN), ("crate.a", a)], &[]), Ok(()));
    let s = "struct P {\n    x: i64,\n}\n";
    let err = verdict(&[("crate", MAIN), ("crate.s", s)], &[]).unwrap_err();
    assert!(err.contains("crate.s (struct)") && err.contains("owner_sensitive_imported_body"));
    let (mut scope, items) = project(&[("crate", MAIN), ("crate.a", a), ("crate.z", a)]);
    scope.marked = false;
    assert_eq!(scope.prove(&items, || None), Ok(()));
}
