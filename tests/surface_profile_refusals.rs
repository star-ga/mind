// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! No text has two meanings in two profiles (rows 192, 193 and 212).
//!
//! The head rule, a loop bound of more than one atom, `..=` and the block expression are
//! `std-surface` forms. The low-level-only parser read two of them as another program:
//! `if a { } { 1 }` as `if (a{ }) { 1 }`, and `for x in 0..b { } { .. }` with
//! the second brace as the body. It refuses each form now, and the ones with a second reading
//! name `std-surface`. Each row runs in both profiles. The full one accepts the text, but it
//! refuses a name before `{ } {` in a head: there both readings are real.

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
fn braces_of_one_expression_are_a_block_in_the_full_profile_only() {
    for text in ["return { a };", "let s = { a + 1 }; return s;"] {
        let module = parse(&body(text)).unwrap_or_else(|errors| panic!("{text}: {errors:?}"));
        assert_eq!(format!("{module:?}").contains("SetLit"), low(), "{text}");
    }
}

#[test]
fn braces_with_a_statement_are_never_a_set() {
    for text in [
        "return { b; a };",
        "let s = { let c = a; c + 1 }; return s;",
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
        "if a { } else { b; } return 1;",
        "for x in 0..b { } return 1;",
    ] {
        if let Some(module) = surface_only(text, "`std-surface`") {
            let dump = format!("{:?}", stmts(&module)[0]);
            assert!(!dump.contains("StructLit"), "{text}: {dump}");
        }
    }
}

/// `Name { } {` is a record and the body, or an empty body and a block: refused in both profiles.
#[test]
fn a_name_before_two_braces_has_two_readings() {
    for text in [
        "if a { } { 1 }",
        "for x in 0..b { } { b; }",
        "for x in b { } { b; }",
        "match a { } { 1 }",
    ] {
        let errors = parse(&body(text)).expect_err(text);
        let needle = match (low(), text.starts_with("match")) {
            (true, _) => "`std-surface`",
            (false, false) => "two readings",
            (false, true) => "expected `=>`", // the second braces are the arms
        };
        assert!(errors[0].message.contains(needle), "{text}: {errors:?}");
    }
}

/// The full profile refuses `text`, the body of a function behind `items`, at the first `at`.
#[cfg(feature = "std-surface")]
fn refused_at(items: &str, text: &str, at: &str, needle: &str) {
    let errors = parse(&format!("{items}{}", body(text))).expect_err(text);
    let place = items.len() + body("").len() - " }\n".len() + text.find(at).expect(at);
    assert!(errors[0].message.contains(needle), "{text}: {errors:?}");
    assert_eq!(errors[0].offset, place, "{text}: {errors:?}");
}

/// One rule for each spelling of a name in a head. Braces on the next line are the block.
#[test]
#[cfg(feature = "std-surface")]
fn a_name_before_empty_braces_in_a_head_has_one_rule() {
    for (items, name) in [
        ("", "E"),
        ("import m;\n", "m.R"),
        ("enum C { Red, Blue }\n", "C.Blue"),
        ("import m;\n", "m::R"),
        ("", "C::Blue"),
    ] {
        for next in ["{ 1, 2 }", "- 1", "& 1", "[0]", "return 1;"] {
            let text = format!("if a == {name}\n{{ }}\n{next}");
            let module = parse(&format!("{items}{}", body(&text))).expect(&text);
            let dump = format!("{:?}", module.items.last());
            assert!(!dump.contains("StructLit"), "{text}: {dump}");
        }
        for (n, b) in [(" ", " "), ("", "\n"), (" ", "\n")] {
            let record = format!("{name}{n}{{{b}}}");
            for word in ["if", "while", "for x in 0.."] {
                for next in ["{ 1, 2 }", "- 1", "& 1", "[0]", "* 1", "| 1", "@ b"] {
                    let text = format!("{word} {record}{b}{next} {{ b; }}");
                    let both = format!("`({name} {{ }})` is a record, `({name}) {{ }}` is");
                    refused_at(items, &text, name, &both);
                }
            }
            for (text, want) in [
                (format!("if a == {record} && b == 1 {{ }}"), true),
                (format!("if {record}{b}+ 1 == b {{ }}"), true),
                (format!("match {record}{b}{{ _ => 1 }}"), true),
                (format!("if a == {record}{b}return 1;"), false),
                (format!("if ({name}){n}{{{b}}}{b}{{ 1, 2 }}"), false),
                (format!("if a == ({name} {{ }}) {{ }}"), true),
            ] {
                let source = format!("{items}{}", body(&text));
                let module = parse(&source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
                let dump = format!("{:?}", module.items.last());
                // Empty braces on a variant without a value are that variant, not a record.
                let variant = items.starts_with("enum");
                assert_eq!(
                    dump.contains("StructLit"),
                    want && !variant,
                    "{source}: {dump}"
                );
                assert_eq!(
                    dump.contains("\"C::Blue\""),
                    name.ends_with("Blue"),
                    "{source}: {dump}"
                );
            }
        }
    }
}

/// `tensor.dot`, `tensor.matmul`, `tensor.relu` and `grad` have brackets like each other call.
#[test]
#[cfg(feature = "std-surface")]
fn the_head_does_not_reach_into_a_tensor_call() {
    for call in [
        "tensor.dot(E { }, E { })",
        "tensor.matmul(E { }, E { })",
        "tensor.relu(E { })",
        "grad(E { }, wrt = [a])",
    ] {
        let text = format!("if {call} == 1 {{ }}");
        let module = parse(&body(&text)).unwrap_or_else(|e| panic!("{text}: {e:?}"));
        assert!(format!("{module:?}").contains("StructLit"), "{text}");
    }
}

/// A map or a set is no bound, also as an operand of `&&` and `||`.
#[test]
#[cfg(feature = "std-surface")]
fn a_literal_in_a_logical_bound_is_refused() {
    let needle = "a map or a set is no bound of a range";
    for text in [
        "for x in 0..a || { 1 } { }",
        "for x in 0..{ 1 } && a { }",
        "for x in { 1, } && a..4 { }",
    ] {
        refused_at("", text, "{ 1", needle);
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
