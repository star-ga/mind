// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare name that is a variant of several enums and nothing else has no owner: E2002 at the
//! name, as a value and a call, where no written type selects the enum. As a pattern it means
//! the enum of the value that is matched, and is refused where no type gives one. A binding, a
//! function or a constant of that name is the meaning of the name.

#![cfg(feature = "std-surface")]

use libmind::parser::parse;
use libmind::type_checker::check_module_types_in_file;

const UNIT: &str = "enum A { X, Y, }\nenum B { X, Z, }\n";
const LIST: &str = "enum A { X(i64), Y, }\nenum B { X(i64), Z, }\n";

fn errors(source: &str) -> Vec<(String, usize, usize, String)> {
    let module = parse(source).expect("parse");
    let found = check_module_types_in_file(&module, source, Some("t.mind"), &Default::default());
    let place = |d: &libmind::diagnostics::Diagnostic| {
        let span = d.span.as_ref().map(|s| (s.line, s.column));
        let (line, column) = span.unwrap_or_default();
        (d.code.to_string(), line, column, d.message.clone())
    };
    found.iter().map(place).collect()
}

fn in_main(enums: &str, body: &str) -> String {
    format!("{enums}fn main() -> i64 {{\n{body}\n}}\n")
}

/// The one refusal of `source` is E2002 at the place, and it names both enums.
fn refused(source: &str, line: usize, column: usize) {
    let found = errors(source);
    assert_eq!(found.len(), 1, "{source}\n{found:?}");
    let (code, at_line, at_column, message) = &found[0];
    let place = (code.as_str(), *at_line, *at_column);
    assert_eq!(place, ("E2002", line, column), "{source}\n{found:?}");
    for part in ["ambiguous bare enum variant `X`", "`A::X`", "`B::X`"] {
        assert!(message.contains(part), "{part} is not in: {message}");
    }
}

fn accepted(source: &str) {
    assert_eq!(errors(source), Vec::new(), "{source}");
}

#[test]
fn a_value_is_refused() {
    let at = |body: &str, line, column| refused(&in_main(UNIT, body), line, column);
    at("    let e = X;\n    return 0;", 4, 13);
    at("    let v: B = X;\n    return 0;", 4, 16);
    at("    let o = Some(X);\n    return 0;", 4, 18);
    at(
        "    return match X {\n        A::X => 1,\n        _ => 2,\n    };",
        4,
        18,
    );
    at(
        "    if true {\n        let X = 1;\n    }\n    let v = X;\n    return 0;",
        7,
        13,
    );
}

#[test]
fn a_type_with_the_name_is_no_value() {
    let record = format!("struct X {{ a: i64, }}\n{UNIT}");
    refused(&in_main(&record, "    let v = X;\n    return 0;"), 5, 13);
    accepted(&in_main(
        &record,
        "    let v = X { a: 7 };\n    return v.a;",
    ));
}

#[test]
fn a_call_is_refused() {
    refused(&in_main(LIST, "    let e = X(1);\n    return 0;"), 4, 13);
    refused(
        &in_main(
            LIST,
            "    let v: A =\n        X(\n            1,\n        );\n    return 0;",
        ),
        5,
        9,
    );
}

#[test]
fn a_pattern_of_an_unknown_value_is_refused() {
    let body = "    let e = 5;\n    return match e {\n        X(v) => v,\n        _ => 0,\n    };";
    refused(&in_main(LIST, body), 6, 9);
}

#[test]
fn a_pattern_means_the_enum_of_the_value() {
    let arms = "match e { X(v) => v, Y => 0, }";
    for body in [
        format!("    let e: A = A::X(5);\n    return {arms};"),
        format!("    let e = A::X(5);\n    return {arms};"),
        format!("    let e = A::Y;\n    return {arms};"),
        format!("    return match A::X(5) {{ X(v) => v, Y => 0, }};"),
        format!("    let e = Some(A::X(5));\n    return match e {{ Some(X(v)) => v, _ => 0, }};"),
        format!("    let e = (A::X(5), 1);\n    return match e {{ (X(v), k) => v + k, _ => 0, }};"),
    ] {
        accepted(&in_main(LIST, &body));
    }
    for other in [
        "fn f(e: A) -> i64 {\n    return match e { X(v) => v, Y => 0, };\n}\n",
        "struct S { e: B }\nfn f(s: S) -> i64 {\n    return match s.e { X(v) => v, Z => 0, };\n}\n",
        "fn g() -> B {\n    return B::Z;\n}\nfn f() -> i64 {\n    return match g() { X(v) => v, Z => 0, };\n}\n",
        "enum C { W(B), V }\nfn f(c: C) -> i64 {\n    return match c { W(X(v)) => v, _ => 0, };\n}\n",
    ] {
        accepted(&format!("{LIST}{other}"));
    }
}

/// An arm that writes another enum does not give the name to it: the type of the value does. On a
/// number no enum is meant, so nothing is ambiguous: its pattern is the one refusal.
#[test]
fn a_written_arm_stands_in_for_no_type() {
    let lists = "enum A { X(i64), Y, }\nenum B { X(i64), Z, }\nenum C { W, }\n";
    // A number is no value of `A`: the program ended with a memory fault.
    let number = errors(&in_main(
        lists,
        "    let e = 5;\n    return match e { A::Y => 0, X(v) => v, _ => 1, };",
    ));
    let codes: Vec<&str> = number.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(codes, ["E2001"], "{number:?}");
    let source = in_main(
        lists,
        "    let e = C::W;\n    return match e {\n        A::Y => 0,\n        X(v) => v,\n        _ => 1,\n    };",
    );
    let found = errors(&source);
    let mut places: Vec<(&str, usize, usize)> =
        found.iter().map(|e| (e.0.as_str(), e.1, e.2)).collect();
    places.sort_by_key(|p| p.1);
    // The arm of another enum than the value has its own report.
    assert_eq!(places, [("E2001", 6, 18), ("E2002", 8, 9)], "{found:?}");
    let name = found.iter().find(|e| e.0 == "E2002").expect("E2002");
    for part in ["ambiguous bare enum variant `X`", "`A::X`", "`B::X`"] {
        assert!(name.3.contains(part), "{part} is not in: {}", name.3);
    }
}

/// The enum of the value is the only one: a variant of another enum has no owner.
#[test]
fn a_part_of_the_enum_of_the_value_is_counted() {
    let lists = "enum A { X(i64), Y, }\nenum B { X(i64, i64), Z, }\n";
    let found = errors(&in_main(
        lists,
        "    let e: B = B::Z;\n    return match e { X(v) => v, Z => 0, };",
    ));
    let codes: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(codes, ["E2001"], "{found:?}");
}

#[test]
fn a_function_of_a_module_block_is_checked_the_same_way() {
    let block = "module m {\n    enum A { X, Y, }\n    enum B { X, Z, }\n    \
                 pub fn f() -> i64 {\n        let e = X;\n        return 0;\n    }\n}\n";
    refused(block, 5, 17);
}

#[test]
fn another_meaning_of_the_name_wins() {
    for body in [
        "    let a = A::X;\n    let b = B::X;\n    return 0;",
        "    let X = 7;\n    return X;",
        "    let (X, k) = (3, 4);\n    return X + k;",
        "    let mut s = 0;\n    for X in 3..5 {\n        s = s + X;\n    }\n    return s;",
        "    return match Some(7) {\n        Some(X) => X,\n        None => 0,\n    };",
    ] {
        accepted(&in_main(UNIT, body));
    }
    accepted(&in_main(
        &format!("{UNIT}const X: i64 = 7;\n"),
        "    return X;",
    ));
    let function = "fn X(n: i64) -> i64 {\n    return n;\n}\n";
    accepted(&in_main(&format!("{LIST}{function}"), "    return X(7);"));
}

/// The file alone, without the table of a project.
#[test]
fn a_function_of_std_wins_too() {
    for (name, args, codes) in [
        ("vec_len", "0", &[][..]),
        ("toml_parse", "0, 0", &[]),
        ("vec_sum", "0", &["E2002"]),
    ] {
        let enums = format!("enum A {{ {name}, Y, }}\nenum B {{ {name}, Z, }}\n");
        let body = format!("    let r = {name}({args});\n    return 0;");
        let source = in_main(
            &format!("import std.vec;\nimport std.toml;\n{enums}"),
            &body,
        );
        let found = errors(&source);
        let found: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
        assert_eq!(found, codes, "{source}");
    }
}

/// The number of parts is not counted for a name that is refused as ambiguous.
#[test]
fn an_ambiguous_name_has_one_report() {
    let lists = "enum A { X(i64), Y, }\nenum B { X(i64), Z, }\n";
    for (enums, body) in [
        (UNIT, "    let r = X(1);\n    return 0;"),
        (lists, "    let r = X(1, 2);\n    return 0;"),
        (
            UNIT,
            "    return match 3 {\n        X(k) => k,\n        _ => 0,\n    };",
        ),
    ] {
        let found = errors(&in_main(enums, body));
        let codes: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
        assert_eq!(codes, ["E2002"], "{body}: {found:?}");
    }
}

#[test]
fn a_binding_with_the_name_of_a_variant_is_no_function() {
    for enums in [LIST, "enum A { X(i64), Y, }\n"] {
        let found = errors(&in_main(
            enums,
            "    let X = 5;\n    let r = X(1);\n    return 0;",
        ));
        let codes: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
        assert_eq!(codes, ["E2012"], "{found:?}");
    }
}

#[test]
fn a_store_to_the_bare_name_makes_no_variable() {
    let found = errors(&in_main(UNIT, "    X = 3;\n    return 0;"));
    let codes: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(codes, ["E2009"], "{found:?}");
}

#[test]
fn a_function_with_the_name_of_a_variant_is_no_value() {
    let function = "fn X(n: i64) -> i64 {\n    return n;\n}\n";
    let body = "    let v = X;\n    return 0;";
    let found = errors(&in_main(&format!("{UNIT}{function}"), body));
    let codes: Vec<&str> = found.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(codes, ["E2037"], "{found:?}");
    // One enum has the name: the bare name is its variant.
    let one = format!("enum A {{ X, Y, }}\n{function}");
    accepted(&in_main(&one, "    let e: A = X;\n    return 0;"));
    accepted(&in_main(
        &one,
        "    let e = A::X;\n    if e == X {\n        return 1;\n    }\n    return 0;",
    ));
}

#[test]
fn the_name_of_a_variant_is_no_record() {
    let one = "enum A { X { a: i64 }, Y, }\n";
    let two = format!("{one}enum B {{ X {{ a: i64 }}, Z, }}\n");
    for (enums, line) in [(one, 3), (two.as_str(), 4)] {
        let value = errors(&in_main(enums, "    let e = X { a: 5 };\n    return 0;"));
        let pattern = errors(&in_main(
            enums,
            "    let e = A::X { a: 5 };\n    return match e {\n        X { a } => a,\n        _ => 0,\n    };",
        ));
        for (found, place) in [(value, (line, 13)), (pattern, (line + 2, 9))] {
            assert_eq!(found.len(), 1, "{found:?}");
            assert_eq!(
                (found[0].0.as_str(), (found[0].1, found[0].2)),
                ("E2002", place)
            );
            assert!(found[0].3.contains("`A::X`"), "{found:?}");
        }
        accepted(&in_main(enums, "    let e = A::X { a: 5 };\n    return 0;"));
    }
}
