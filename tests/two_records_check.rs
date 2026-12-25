// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of the file and one of an import with one name, that both have a function for one
//! method: `value.add(..)` can call the wrong one, and the check says so at the function of the
//! file. Known limit: the build calls the function of the file, also for a value of the import.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test two_records_check`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, check};

const STORE: &str = "pub struct List { n: i64 }
pub fn open(n: i64) -> List { return List { n: n } }
pub fn list_add(l: List, x: i64) -> i64 { return l.n + x }
";
const WORDS: &str = "both have a record `List` with a function `list_add`";
const CALL: &str = "fn score() -> i64 { let a = store.open(10)\n    return a.add(7) }";

#[test]
fn two_methods_of_records_with_one_name_are_named() {
    for (stem, own) in [
        (
            "plain",
            "fn list_add(l: List, x: i64) -> i64 { return l.n + 50 }",
        ),
        (
            "generic",
            "fn list_add<T>(l: List, x: T) -> i64 { return l.n + 50 }",
        ),
    ] {
        let main = format!("import store;\nstruct List {{ n: i64 }}\n{own}\n{CALL}");
        let (rc, log) = check(&format!("two_{stem}"), &main, &[("store", STORE)]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert_eq!(log.matches(WORDS).count(), 1, "{stem}: {log}");
    }
}

#[test]
fn one_record_or_one_method_has_no_warning() {
    for (stem, own) in [
        ("no_method", "struct List { n: i64 }"),
        (
            "other_method",
            "struct List { n: i64 }\nfn list_sum(l: List) -> i64 { return l.n }",
        ),
        ("no_record", "fn list_sum(x: i64) -> i64 { return x }"),
    ] {
        let main = format!("import store;\n{own}\n{CALL}");
        let (rc, log) = check(&format!("one_{stem}"), &main, &[("store", STORE)]);
        assert_eq!(rc, 0, "{stem}: {log}");
        assert!(!log.contains("both have a record"), "{stem}: {log}");
        assert_build(&format!("one_{stem}_run"), &main, &[("store", STORE)], 17);
    }
}
