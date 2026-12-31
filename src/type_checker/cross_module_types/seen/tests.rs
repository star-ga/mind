// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The check of a folder walks the table of all its files a fixed number of times for a file, and
//! its answer does not depend on what the process checked before.

use std::cell::Cell;
use std::path::PathBuf;

use crate::project::active_module_table::Guard;
use crate::project::module_table::build_module_table;
use crate::project::single_file_scope::{install_for_check, shared_names};
use crate::qualified_enums::ModuleGuard;
use crate::type_checker::{TypeEnv, check_module_types_in_file};

thread_local! {
    pub(super) static ASKED: Cell<usize> = const { Cell::new(0) };
}

type Files = Vec<(PathBuf, String)>;

/// The findings of each file of a folder check, and how often the table was walked.
fn check(files: &Files) -> (Vec<String>, usize) {
    ASKED.with(|asked| asked.set(0));
    let _shared = install_for_check(files, true).expect("a folder");
    let names = shared_names(files);
    let found = files.iter().map(|(path, source)| {
        let _name = names(path);
        let module = crate::parser::parse(source).expect("parses");
        let env = TypeEnv::default();
        let found = check_module_types_in_file(&module, source, path.to_str(), &env);
        let lines = found
            .iter()
            .map(|d| format!("{} {:?}\n", d.code, d.message));
        format!("{}: {}", path.display(), lines.collect::<String>())
    });
    (found.collect(), ASKED.with(Cell::get))
}

fn folder(name: &str, sources: impl IntoIterator<Item = String>) -> Files {
    let files = sources.into_iter().enumerate();
    files
        .map(|(n, source)| (PathBuf::from(format!("{name}/m{n}.mind")), source))
        .collect()
}

fn tiny(count: usize) -> Files {
    let source = |n| {
        format!(
            "pub struct S{n} {{\n    a: i64,\n}}\n\npub fn f{n}(a: i64) -> i64 {{\n    return a + 1;\n}}\n\n\
             pub fn g{n}(s: S{n}) -> i64 {{\n    return f{n}(s.a);\n}}\n"
        )
    };
    folder("tiny", (0..count).map(source))
}

/// No pass of the check of a file asks for its own.
#[test]
fn a_folder_check_walks_the_table_one_time_for_a_file() {
    for count in [4, 12] {
        let (found, asked) = check(&tiny(count));
        assert_eq!(found.len(), count);
        assert!(asked >= count, "the count sees the walks: {asked}");
        assert!(asked <= count + 1, "{asked} walks for {count} files");
    }
}

/// Nor does the table that is made to ask what an import gives a file. It is made here: one file calls
/// a name that `std.fs` gives on, and another one has a function of that name without `pub`. A whole
/// table would look for the reads of each file, for one function ends without a value, and a method is
/// called in each.
// Mutant: `Program::gives` in `given_on` asks a whole `build_module_table`.
#[test]
fn a_question_for_an_import_walks_no_table() {
    let asks = [
        "import std.fs;\npub fn first(p: string) -> i64 {\n    return read_dir(p);\n}\n",
        "fn read_dir(a: i64) -> i64 {\n    return a + 1;\n}\n",
        "pub fn find(a: i64) -> i64 {\n    let mut i: i64 = a;\n    while i < 9 {\n        i = i + 1;\n    }\n}\n",
    ];
    let method = |n| format!("pub fn h{n}(v: string) -> i64 {{\n    return v.len();\n}}\n");
    let sources = asks.map(str::to_string).into_iter();
    let files = folder("asks", sources.chain((0..12).map(method)));
    let (found, asked) = check(&files);
    assert_eq!(found.len(), 15);
    assert!(asked >= 15, "the count sees the walks: {asked}");
    assert!(asked <= 16, "{asked} walks for 15 files");
}

/// Two programs with the same file names: other imports of std, an own type named like one of std,
/// and a function of one name with another number of parameters. The first file of each check has
/// the name of the last one of the check before it.
#[test]
fn an_answer_does_not_depend_on_the_program_checked_before() {
    let program = |all: [&str; 2]| folder("p", all.map(str::to_string));
    let left = program([
        "import std.string;\npub fn pick(s: string) -> i64 {\n    return string_len(s);\n}\n",
        "pub fn use_it() -> i64 {\n    return pick(\"abc\");\n}\n",
    ]);
    let right = program([
        "pub struct String {\n    n: i64,\n}\npub fn pick(s: String, by: i64) -> i64 {\n    return s.n + by;\n}\n",
        "import std.vec;\npub fn use_it(n: i64) -> i64 {\n    return pick(String { n: n }, 1);\n}\n",
    ]);
    let wrong = program([&left[0].1, &right[1].1]);
    let reversed = |files: &Files| {
        let files: Files = files.iter().rev().cloned().collect();
        let mut found = check(&files).0;
        found.reverse();
        found
    };
    let [one, other, mixed] = [&left, &right, &wrong].map(|files| {
        let files = files.clone();
        let run = std::thread::spawn(move || check(&files).0);
        run.join().expect("a check")
    });
    assert_ne!(other[1], mixed[1], "the number of parameters is judged");
    for _ in 0..2 {
        assert_eq!(check(&left).0, one);
        assert_eq!(reversed(&right), other);
        assert_eq!(check(&wrong).0, mixed);
        assert_eq!(reversed(&left), one);
        assert_eq!(check(&right).0, other);
        assert_eq!(reversed(&wrong), mixed);
    }
}

/// One table and one module path: the C names of the file decide, also after a scope in a scope.
#[test]
fn a_scope_keeps_its_own_answer() {
    let parse = |source: &str| crate::parser::parse(source).expect("parses");
    let bare = parse("pub fn f() -> i64 {\n    return 1;\n}\n");
    let with_c = parse("extern \"C\" {\n    fn pick(a: i64) -> i64;\n}\n");
    let gives = parse("pub fn pick(a: i64) -> i64 {\n    return a;\n}\n");
    let table = build_module_table(&[("crate.gives".to_string(), &gives)]);
    let _table = Guard::install(table);
    let _name = ModuleGuard::install("crate.reads");
    let sees = || super::fns().get("pick").is_some();
    let _outer = super::file_scope(&bare);
    assert!(sees());
    {
        let _inner = super::file_scope(&with_c);
        assert!(!sees(), "the C function has the name");
    }
    assert!(sees());
}
