// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! No text has two meanings in two profiles (rows 192, 193 and 212).
//!
//! The head rule, a loop bound of more than one atom, `..=` and the block expression are
//! `std-surface` forms. The low-level-only parser read three of them as another program:
//! `{ a }` as a set, `if a { } { 1 }` as `if (a{ }) { 1 }`, and `for x in 0..b { } { .. }` with
//! the second brace as the body. It refuses each form now, and the ones with a second reading
//! name `std-surface`. Each row runs in both profiles: the full one accepts the text.

use libmind::ast::{Module, Node};
use libmind::parser::parse;

/// Is this the low-level-only profile?
fn low() -> bool {
    !cfg!(feature = "std-surface")
}

fn body(text: &str) -> String {
    format!("fn f(a: i64, b: i64) -> i64 {{ {text} }}\n")
}

fn stmts(module: &Module) -> &[Node] {
    match &module.items[0] {
        Node::FnDef(fd, _) => &fd.body,
        other => panic!("a function: {other:?}"),
    }
}

/// The low profile refuses `text` with `needle`; the full profile reads it.
fn surface_only(text: &str, needle: &str) -> Option<Module> {
    match parse(&body(text)) {
        Err(errors) => {
            assert!(low(), "{text}: std-surface has this form: {errors:?}");
            let said = format!("{errors:?}");
            assert!(
                said.contains(needle),
                "{text}: {needle:?} is absent: {said}"
            );
            None
        }
        Ok(module) => {
            assert!(!low(), "{text}: the low profile must refuse it: {module:?}");
            Some(module)
        }
    }
}

#[test]
fn a_brace_of_one_expression_is_never_a_set() {
    for text in [
        "return { a };",
        "let s = { a + 1 }; return s;",
        "return { let c = a; c };",
    ] {
        if let Some(module) = surface_only(text, "`std-surface`") {
            let dump = format!("{module:?}");
            assert!(dump.contains("Block"), "{text}: {dump}");
            assert!(!dump.contains("SetLit"), "{text}: {dump}");
        }
    }
}

#[test]
fn a_name_before_an_empty_block_ends_the_head() {
    for text in [
        "if a { } { 1 }",
        "for x in 0..b { } { b; }",
        "for x in b { } { b; }",
        "if a { } else { b; } return 1;",
        "match a { } { 1 }",
    ] {
        if !low() && text.starts_with("match") {
            continue; // an empty `match` is no program in either profile
        }
        if let Some(module) = surface_only(text, "`std-surface`") {
            let dump = format!("{:?}", stmts(&module)[0]);
            assert!(!dump.contains("StructLit"), "{text}: {dump}");
        }
    }
}

#[test]
fn the_inclusive_range_names_its_profile() {
    let text = "for x in 0..=3 { b; } return 1;";
    if let Some(module) = surface_only(text, "`std-surface`") {
        let Node::For { end, .. } = &stmts(&module)[0] else {
            panic!("a counting loop");
        };
        assert!(format!("{end:?}").contains("Int(4)"), "{end:?}");
    }
}

/// These have no second reading: the low profile stops at the operator.
#[test]
fn a_bound_of_more_than_one_atom_is_a_surface_form() {
    for text in [
        "for x in 0..b - 1 { b; } return 1;",
        "for x in a + 1..b { b; } return 1;",
    ] {
        surface_only(text, "expected");
    }
}

/// The forms that both profiles have read the same in both.
#[test]
fn the_shared_forms_keep_one_reading() {
    for (text, kind) in [
        ("return { a, };", "SetLit"),
        ("return { a, b };", "SetLit"),
        ("return { a: b };", "MapLit"),
        ("return { };", "MapLit"),
        ("if a { b; } return 1;", "If"),
        ("for x in 0..b { b; } return 1;", "For"),
        ("if (P { }) == a { b; } return 1;", "StructLit"),
        ("let p = P { }; return 1;", "StructLit"),
    ] {
        let module = parse(&body(text)).unwrap_or_else(|e| panic!("{text}: {e:?}"));
        let dump = format!("{module:?}");
        assert!(dump.contains(kind), "{text}: {kind} is absent: {dump}");
    }
}
