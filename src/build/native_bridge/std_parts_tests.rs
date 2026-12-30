// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use super::super::elf_note::tests::elf_with_notes;
use super::super::elf_note::{mind_notes_of_elf, std_note_of_elf};
use super::*;
use crate::build::native_scope::NativeSource;

const SEED: [&str; 2] = ["string", "vec"];

fn names(programs: &[&str]) -> Vec<&'static str> {
    let sources = programs.iter().enumerate().map(|(i, text)| NativeSource {
        module_path: format!("crate.m{i}"),
        path: PathBuf::new(),
        source: text.as_bytes().to_vec(),
        is_entry: i == 0,
    });
    let set = NativeSourceSet::Project {
        sources: sources.collect(),
    };
    let parts = of(&set, &SEED, &[]).expect("std texts");
    parts.iter().map(|part| part.module).collect()
}

#[test]
fn a_module_comes_one_time_in_the_order_of_the_names() {
    let expected = [
        "detmath",
        "detmath_arc",
        "detmath_circle",
        "detmath_exp",
        "detmath_hypot",
        "detmath_limbs",
        "detmath_power",
        "detmath_power_rows",
        "detmath_sine",
        "detmath_whole",
        "string_edit",
        "string_text",
        "string_utf8",
    ];
    for programs in [
        [
            "import std.string_edit;\nimport std.detmath;",
            "import std.detmath;",
        ],
        [
            "import std.detmath;",
            "import std.detmath;\nimport std.string_edit;",
        ],
    ] {
        assert_eq!(names(&programs), expected);
    }
}

#[test]
fn a_program_without_such_an_import_gets_nothing() {
    // `min` is a number function of std, which the route of the number calls gives.
    let calls = "import std.vec;\nimport std.math;\nfn main() -> i64 { return min(1, 2); }";
    assert!(names(&[calls]).is_empty());
    assert!(names(&["fn main( {"]).is_empty());
}

fn clash(modules: &[&str], sources: &[&str], seed: usize) -> Option<String> {
    let sources: Vec<Vec<u8>> = sources.iter().map(|s| s.as_bytes().to_vec()).collect();
    shared_name(modules, &sources, seed, &[]).err()
}

#[test]
fn a_name_of_two_texts_is_refused_with_both() {
    let seed = "fn grow(n: i64) -> i64 { return n; }\nextern \"C\" {\n    unsafe fn kill(p: i32) -> i32;\n}";
    let own = "fn far(n: i64) -> i64 { return n; }";
    assert_eq!(clash(&["a", "b"], &[seed, own], 1), None);
    let cases = [
        ("fn grow(n: i64) -> i64 { return 1; }", "`std.a`", "grow"),
        ("const grow: i64 = 1;", "`std.a`", "grow"),
        (
            "pub fn kill(p: i64) -> i64 { return p; }",
            "`std.a`",
            "kill",
        ),
        (
            "fn __mind_alloc(n: i64) -> i64 { return n; }",
            "the compiler",
            "__mind_alloc",
        ),
    ];
    for (text, other, name) in cases {
        let why = clash(&["a", "b"], &[seed, text], 1).expect(text);
        let start = format!("`std.b` and {other} both declare `{name}`");
        assert!(why.starts_with(&start), "{why}");
        assert!(why.contains("(scope.std_name_declared_twice)"), "{why}");
        // Between two texts behind the seed too, and never between two texts of the seed.
        if other == "`std.a`" {
            assert!(clash(&["s", "a", "b"], &[own, seed, text], 1).is_some());
            assert_eq!(clash(&["a", "b", "c"], &[seed, text, own], 2), None);
        }
    }
    // One C function, declared in two texts.
    let same = "extern \"C\" {\n    unsafe fn kill(p: i32) -> i32;\n}";
    assert_eq!(clash(&["a", "b"], &[seed, same], 1), None);
}

#[test]
fn each_shipped_module_but_posix_has_names_of_its_own_beside_the_seed() {
    let seed = super::super::frozen_std_seed_modules();
    let shipped = STDLIB_MIND_SOURCES.iter();
    let others = shipped.filter_map(|(path, _)| path.strip_prefix("std."));
    let others = others.filter(|m| !seed.contains(m) && *m != "posix");
    let mut modules: Vec<&str> = seed.iter().copied().chain(others).collect();
    let text = |m: &&str| {
        std_source(&format!("std.{m}"))
            .expect(m)
            .as_bytes()
            .to_vec()
    };
    let mut sources: Vec<Vec<u8>> = modules.iter().map(text).collect();
    assert_eq!(modules.len() + 1, STDLIB_MIND_SOURCES.len());
    assert_eq!(shared_name(&modules, &sources, seed.len(), &[]), Ok(()));
    modules.push("posix");
    sources.push(text(&"posix"));
    let why = shared_name(&modules, &sources, seed.len(), &[]).expect_err("posix");
    assert!(why.starts_with("`std.posix` and `std."), "{why}");
    // The names of the declarations are the ones of the whole texts: a comment more makes each text
    // another one than the shipped one.
    let others: Vec<Vec<u8>> = sources
        .iter()
        .map(|text| [text, &b"\n// more\n"[..]].concat())
        .collect();
    let whole = shared_name(&modules, &others, seed.len(), &[]).expect_err("posix");
    assert_eq!(why, whole);
}

#[test]
fn the_note_has_the_program_alone_and_two_hashes_for_another_text() {
    let shipped = std_source("std.detmath").unwrap().as_bytes().to_vec();
    let part = |source| StdPart {
        module: "detmath",
        source,
        own: false,
    };
    let text = evidence(&[part(shipped.clone())], b"abc");
    // sha256 of "abc", FIPS 180-4.
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let used = sha256_hex(&shipped);
    assert_eq!(text, format!("program {abc}\nstd.detmath {used}\n"));
    let other = evidence(&[part(b"abc".to_vec())], b"abc");
    assert_eq!(
        other,
        format!("program {abc}\nstd.detmath {abc} bundled {used}\n")
    );
}

#[test]
fn the_note_joins_the_old_ones_and_moves_nothing() {
    // Bytes behind the notes, as the literals of a program: they stay where they are.
    let mut elf = elf_with_notes(&[(2, b"MIND\0", &[9; 32])]);
    elf.extend(b"literal");
    let out = with_note(elf.clone(), "program 12\n").expect("a note");
    assert_eq!(std_note_of_elf(&out), Some("program 12\n"));
    assert_eq!(mind_notes_of_elf(&out).unwrap(), vec![(2, [9; 32])]);
    assert_eq!(out[120..elf.len()], elf[120..]);
    assert_eq!(std_note_of_elf(&elf), None);
    assert!(with_note(b"\x7fELF".to_vec(), "x").is_none());
}
