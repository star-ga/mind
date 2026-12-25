// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A length is never below zero, so a `u64` and a `usize` place hold it.
//!
//! `v.len()` and `vec_len(v)` of `std.vec` have the type `i64`, and every value of them is a
//! `u64`. A length in a narrower place is refused (`E2001`). Another `i64` in a `u64` place has
//! the other sign at the same width: it gets the warning `sign_change`, and so does the result of
//! a function of the program that only has the name `vec_len`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test stored_value_length`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::assert_build;
use libmind::diagnostics::Severity;
use libmind::{parser, type_checker};

/// `v` holds two elements.
fn program(body: &str) -> String {
    format!(
        "import std.vec;\nstruct N {{ n: usize }}\nfn take(n: usize) -> i64 {{ return n as i64; }}\n\
         fn count(v: Vec<i64>) -> usize {{ return vec_len(v); }}\n\
         fn own() -> usize {{ let mut w: Vec<i64> = vec_new(); w = w.push(7); w = w.push(8); return w.len(); }}\n\
         fn score() -> i64 {{ let mut v: Vec<i64> = vec_new(); v = v.push(7); v = v.push(8); {body} }}"
    )
}

#[test]
fn a_length_goes_into_a_u64_and_a_usize_place() {
    for (at, body) in [
        "let n: usize = v.len(); return n as i64;",
        "let n: u64 = v.len(); return n as i64;",
        "let n: usize = vec_len(v); return n as i64;",
        "let n: usize = (v.len()); return n as i64;",
        "let mut n: usize = 0; n = v.len(); return n as i64;",
        "return take(v.len());",
        "return count(v) as i64;",
        "return own() as i64;",
        "let c: N = N { n: v.len() }; return c.n as i64;",
    ]
    .iter()
    .enumerate()
    {
        // `mindc test` has no `len` of a vector, so the executable alone gives the value.
        assert_build(&format!("stored_length_{at}"), &program(body), &[], 2);
    }
}

/// The code and severity of the one report of the type check.
fn report(source: &str) -> (&'static str, bool) {
    let module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    let found = type_checker::check_module_types(&module, source, &Default::default());
    assert_eq!(found.len(), 1, "{source}: {found:?}");
    (
        found[0].code,
        matches!(found[0].severity, Severity::Warning),
    )
}

#[test]
fn another_i64_is_warned() {
    for source in [
        "fn f(k: i64) -> u64 { let n: u64 = k; return n; }",
        // A function of the program with the name of the std one gives what it gives.
        "fn vec_len(k: i64) -> i64 { return 0 - k; }\nfn f() -> u64 { let n: u64 = vec_len(1); return n; }",
    ] {
        assert_eq!(report(source), ("sign_change", true), "{source}");
    }
}

#[test]
fn a_length_in_a_narrower_place_is_warned() {
    // Release 0.10.6 builds it, and a length is small: the refusal waits for a later release.
    // A difference of a length can be below zero: it has the other sign, and gets the warning.
    for (body, code, ok) in [
        (
            "let n: u32 = v.len(); return n as i64;",
            "does not fit is cut",
            true,
        ),
        (
            "let n: usize = v.len() - 3; return n as i64;",
            "sign_change",
            true,
        ),
    ] {
        let source = program(body);
        let dir = tempfile::tempdir().expect("scratch folder");
        std::fs::write(dir.path().join("p.mind"), &source).expect("write");
        let out = std::process::Command::new(common::require_mindc())
            .current_dir(dir.path())
            .args(["check", "--no-fmt", "--no-lint", "p.mind"])
            .output()
            .expect("spawn mindc");
        let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
        assert!(
            out.status.success() == ok && text.contains(code),
            "{body}: {text}"
        );
    }
}
