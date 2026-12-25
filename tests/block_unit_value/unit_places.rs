// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A place whose type is unit takes a block with no value: each `RIGHT` row ran before the rule
//! and runs with it. Each `REFUSED` row is the same place with a type that has a value.

use super::{all_ok, all_run, refused, runs};

const ITEMS: &str = "type U = unit;\n\
    struct S { u: unit, n: i64 }\nstruct T { n: unit }\n\
    fn none() { print(1); }\n\
    fn first(x: unit, p: i64) -> i64 { return p; }\n\
    fn pair(x: (), p: i64) -> i64 { return p; }\n\
    fn alias(x: U, p: i64) -> i64 { return p; }\n\
    fn gives(v: i64) -> U { if v > 1 { return { none(); }; } return { print(v); }; }\n\
    fn other(k: i64) { let mut k: unit = none(); let mut only: unit = none(); }\n";

/// The body of `run`, where `p` is 4: each row gives 4.
const RIGHT: &[(&str, &str)] = &[
    (
        "argument_of_branches",
        "return first(if p == 0 { none() } else { none() }, p);",
    ),
    (
        "argument_of_arms",
        "return first(match p { 4 => { none(); } _ => { print(p); } }, p);",
    ),
    ("argument", "return first({ none(); }, p);"),
    ("result", "gives(p);\n    return p;"),
    ("let", "let u: unit = { none(); };\n    return first(u, p);"),
    ("argument_of_the_empty_type", "return pair({ none(); }, p);"),
    ("argument_of_an_alias", "return alias({ print(p); }, p);"),
    (
        "field",
        "let s = S { u: { none(); }, n: 4 };\n    return s.n;",
    ),
    (
        "assignment",
        "let mut u: unit = none();\n    u = { print(p); };\n    return p;",
    ),
    ("only_wildcards", "return match { none(); } { _ => p };"),
    ("tuple", "let (a, b) = ({ none(); }, 4);\n    return b;"),
    (
        "name",
        "let u = { none(); };\n    let w: unit = u;\n    return first(u, p);",
    ),
];

const REFUSED: &[(&str, &str)] = &[
    ("second_argument", "return first(none(), ~{ none(); });"),
    (
        "field_with_a_value",
        "let s = S { u: none(), n: ~{ none(); } };\n    return s.n;",
    ),
    (
        "assignment_to_a_number",
        "let mut k: i64 = 1;\n    k = ~{ none(); };\n    return k;",
    ),
    (
        "literal_arm",
        "return match ~{ none(); } { 1 => 2, _ => p };",
    ),
    (
        "tuple_that_is_read",
        "let (a, b) = (~{ p = 5; }, 4);\n    return a + b;",
    ),
    (
        "name_that_is_read_too",
        "let u = ~{ p = 5; };\n    return first(u, u);",
    ),
];

fn program(body: &str) -> String {
    format!("{ITEMS}fn run() -> i64 {{\n    let mut p: i64 = 4;\n    {body}\n}}\n")
}

#[test]
fn a_place_of_type_unit_takes_a_block_with_no_value() {
    let row = |(name, body): &(&str, &str)| runs(&format!("unit_{name}"), &program(body), 4);
    all_ok(RIGHT.iter().map(row).collect());
    let bodies: Vec<(String, i64)> = RIGHT.iter().map(|(_, b)| (b.to_string(), 4)).collect();
    all_run("unit_places", ITEMS, "    let mut p: i64 = 4;\n", &bodies);
}

#[test]
fn the_same_place_with_a_value_refuses_it() {
    let row = |(name, body): &(&str, &str)| refused(&format!("valued_{name}"), &program(body));
    all_ok(REFUSED.iter().map(row).collect());
}
