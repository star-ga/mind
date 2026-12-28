// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

/// How many modules of std were read for their records. The tables are those of the process.
pub(super) static READ: AtomicUsize = AtomicUsize::new(0);

/// Every bundled std struct has the same schema on both paths.
// Mutant: the first declaration of a name wins, a line that opens with `pub struct` is left out.
#[test]
fn bundled_struct_schemas_equal_the_project_registry() {
    let parsed = super::super::stdlib::parsed_stdlib_modules();
    let registry = super::super::build_global_enums(&parsed);
    assert!(
        registry.structs.contains_key("String"),
        "the bundled std must declare String"
    );
    for (name, schema) in &registry.structs {
        assert_eq!(
            bundled_struct_schema(name),
            Some(schema),
            "bundled schema of std struct {name} differs from the project registry"
        );
    }
    let names = bundled_struct_schema("String").map(|(names, _)| names.as_slice());
    assert_eq!(
        names,
        Some(["addr", "len", "cap"].map(String::from).as_slice())
    );
}

/// The lines of std name each record and no other word.
#[test]
fn the_text_of_std_names_the_module_of_each_record() {
    let all = schemas_of(STDLIB_MIND_SOURCES.iter().map(|(path, _)| *path));
    let named: Vec<_> = declaring_modules().keys().copied().collect();
    assert!(named.len() > 5, "{named:?}");
    assert!(all.keys().map(String::as_str).eq(named), "{all:?}");
    for (name, homes) in declaring_modules() {
        for at in homes {
            assert!(schemas_of([STDLIB_MIND_SOURCES[*at].0]).contains_key(*name));
        }
    }
}

/// Run the test `name` in a process of its own: the tables are those of the process. It reads the
/// bundled std, also while a test beside it names a folder of std in the environment.
fn alone(name: &str, test: impl FnOnce()) {
    const ALONE: &str = "MIND_TEST_SCHEMAS_ALONE";
    if std::env::var_os(ALONE).is_some() {
        return test();
    }
    let name = format!("project::std_struct_schema::tests::{name}");
    let test_program = std::env::current_exe().expect("this test program");
    let out = crate::project::child_env::command(test_program)
        .args(["--exact", &name])
        .env(ALONE, "1")
        .env_remove("MIND_STDLIB_PATH")
        .output()
        .expect("run the test in a process of its own");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && said.contains("1 passed"),
        "{said}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn compile(source: &str) -> usize {
    let before = READ.load(Ordering::Relaxed);
    crate::compile_source(source, &Default::default()).expect("the program compiles");
    READ.load(Ordering::Relaxed) - before
}

/// A program pays for the modules that declare a record it names, once for the process.
// Mutant: `std_method::declared_elsewhere` asks for the record before it looks for a struct; each
// question reads every module with a record.
#[test]
fn a_program_reads_only_the_records_of_std_that_it_names() {
    alone(
        "a_program_reads_only_the_records_of_std_that_it_names",
        || {
            let plain = "pub fn add(a: i64, b: i64) -> i64 { a + b }\n";
            assert_eq!(compile(plain), 0, "a program without a record");
            let own = "struct Pair {\n    a: i64,\n    b: i64,\n}\nfn sum(p: Pair) -> i64 {\n    \
                   return p.a + p.b;\n}\nfn main() -> i64 {\n    let p = Pair { a: 1, b: 2 };\n    \
                   return sum(p);\n}\n";
            assert_eq!(compile(own), 0, "a program with a record of its own");
            let text = "fn main() -> i64 {\n    let s: String = \"ab\";\n    return s.len;\n}\n";
            assert_eq!(compile(text), 1, "a program with a text");
            assert_eq!(compile(text), 0, "the next program with a text");
        },
    );
}

/// A folder of std in the environment of the caller is no part of the count: a test beside this one
/// sets it for a moment.
// Mutant: `alone` gives its process the environment as it is.
#[test]
fn a_folder_of_std_in_the_environment_changes_no_count() {
    let std = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
    let test_program = std::env::current_exe().expect("this test program");
    let out = crate::project::child_env::command(test_program)
        .args([
            "--exact",
            "project::std_struct_schema::tests::a_program_reads_only_the_records_of_std_that_it_names",
        ])
        .env("MIND_STDLIB_PATH", std)
        .output()
        .expect("run the count in a process with a folder of std");
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && said.contains("1 passed"),
        "{said}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
