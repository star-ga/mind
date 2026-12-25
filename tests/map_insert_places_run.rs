// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `PLACE.insert(k, v)` as a statement: the update is written to its place, and each call in the
//! place runs once.
//!
//! `bs[next(c)].ids.insert(1, 7)` is an assignment to `bs[next(c)].ids`. The place stands in it two
//! times, so the lowering names each part of it that a second reading would run again.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_insert_places_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "map_insert_places_run/values.rs"]
mod values;

use common::insert_forms::{DECLS, Form, PLACES, assert_form, assert_twins, program};
use common::project_parity::{Modules, assert_build, assert_refused, check};

fn decls(extra: &str) -> String {
    format!("{DECLS}{PLACES}{extra}")
}

/// The number of runs of `next`, and the lengths of the two elements.
const INDEX: &[Form] = &[
    (
        "index_of_array",
        "let c{: C} = C { n: 0 }\n let bs: array<Bag> = [bag(), bag()]\n bs[next(c)].ids.insert(1, 7)\n return c.n * 1000 + bs[0].ids.length * 100 + bs[1].ids.length",
        1100,
    ),
    (
        "index_of_fixed_array",
        "let c{: C} = C { n: 0 }\n let bs: [Bag; 2] = [bag(), bag()]\n bs[next(c)].ids.insert(1, 7)\n return c.n * 1000 + bs[0].ids.length * 100 + bs[1].ids.length",
        1100,
    ),
    (
        "index_of_field_map",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n s.ms[next(c)].insert(1, 7)\n return c.n * 1000 + s.ms[0].length * 100 + s.ms[1].length",
        1100,
    ),
    (
        "index_of_field_set",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n s.ss[next(c)].add(7)\n return c.n * 1000 + s.ss[0].length * 100 + s.ss[1].length",
        1100,
    ),
    (
        "index_of_field_string",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n s.ns[next(c)].insert(\"a\", 7)\n return c.n * 1000 + s.ns[0].length * 100 + s.ns[0].get(\"a\")",
        1107,
    ),
    // A `push` changes the array in place.
    (
        "index_of_field_array",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n s.rows[next(c)].push(7)\n return c.n * 1000 + s.rows[0].length * 100 + s.rows[1].length",
        1100,
    ),
    (
        "index_in_loop",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n for k in 0..2 { s.ms[next(c)].insert(k, 7) }\n return c.n * 1000 + s.ms[0].length * 100 + s.ms[1].length",
        2101,
    ),
    // Nothing reads the inserts: these numbers were right before.
    (
        "index_unread",
        "let c{: C} = C { n: 0 }\n let bs: array<Bag> = [bag(), bag()]\n bs[next(c)].ids.insert(1, 7)\n return c.n",
        1,
    ),
    // The index gives the field another array: the insert goes into the old one.
    (
        "index_turns_array",
        "let s{: Shelf} = shelf()\n s.ms[turn(s)].insert(1, 7)\n return s.ms[0].length * 100 + 5",
        5,
    ),
];

const CALLS: &[Form] = &[
    (
        "behind_call",
        "let o{: Bag} = bag()\n pick(o).ids.insert(1, 7)\n return o.ids.length * 100 + o.ids.get(1)",
        107,
    ),
    (
        "behind_method",
        "let o{: Bag} = bag()\n o.me().ids.insert(1, 7)\n return o.ids.length * 100 + o.ids.get(1)",
        107,
    ),
    (
        "behind_call_set",
        "let o{: Bag} = bag()\n pick(o).tags.add(7)\n return o.tags.length * 100 + o.tags.contains(7)",
        101,
    ),
    (
        "behind_call_index",
        "let c: C = C { n: 0 }\n let s{: Shelf} = shelf()\n picks(s).ms[next(c)].insert(1, 7)\n return c.n * 1000 + s.ms[0].length * 100 + s.ms[1].length",
        1100,
    ),
    (
        "behind_parentheses",
        "let o{: Bag} = bag()\n (o).ids.insert(1, 7)\n return o.ids.length * 100 + o.ids.get(1)",
        107,
    ),
    // Two names of a map are one map, and an insert changes it in place.
    (
        "map_of_call",
        "let o{: Bag} = bag()\n give(o).insert(1, 7)\n return o.ids.length * 100 + 5",
        105,
    ),
];

#[test]
fn an_index_with_an_effect_runs_once() {
    assert_twins(&decls(""), &[], INDEX);
}

#[test]
fn an_insert_behind_a_call_is_kept() {
    assert_twins(&decls(""), &[], CALLS);
    let import = "pub struct Bag { ids: map<i64, i64> }\n\
         pub fn bag() -> Bag { let m: map<i64, i64> = {}  return Bag { ids: m } }\n\
         pub fn pick(o: Bag) -> Bag { return o }\n\
         pub fn size(o: Bag) -> i64 { return o.ids.length }";
    for (name, statement) in [
        ("direct", "o.ids.insert(1, 7)"),
        ("behind_call", "lib_a.pick(o).ids.insert(1, 7)"),
    ] {
        let form = format!("let o = lib_a.bag()\n {statement}\n return lib_a.size(o) * 100 + 5");
        let name = format!("import_{name}");
        let forms: &[Form] = &[(&name, &form, 105)];
        assert_twins("import lib_a\n", &[("lib_a", import)], forms);
    }
}

/// A call of another file written with its module, in an argument or in the place. The hidden name
/// that it gets is no name of that module.
#[test]
fn a_call_with_its_module_is_kept() {
    let lib = "pub const K: i64 = 2\npub fn half(n: i64) -> i64 { return n + 1 }\n\
         pub fn at(n: i64) -> i64 { return n }";
    let bag = "o.ids.length * 100 + o.ids.get(1)";
    let forms: &[(&str, &str, String, i64)] = &[
        ("field", "o.ids.insert(1, lib_a.half(4))", bag.into(), 105),
        (
            "both",
            "o.ids.insert(lib_a.half(0), lib_a.half(4))",
            bag.into(),
            105,
        ),
        (
            "set",
            "o.tags.add(lib_a.half(4))",
            "o.tags.length * 100 + o.tags.contains(5)".into(),
            101,
        ),
        (
            "index",
            "s.ms[lib_a.at(1)].insert(1, 7)",
            "s.ms[1].length * 100 + s.ms[1].get(1)".into(),
            107,
        ),
        // `K` of the module, beside a `K` of this one.
        (
            "constant",
            "o.ids.insert(lib_a.K, lib_a.half(4))",
            "o.ids.length * 100 + o.ids.get(2)".into(),
            105,
        ),
    ];
    let main = format!("import lib_a\n{}", decls("const K: i64 = 9\n"));
    for (name, statement, read, want) in forms {
        let body = format!(
            "let o{{: Bag}} = bag()\n let s{{: Shelf}} = shelf()\n {statement}\n return {read}"
        );
        let name = format!("qualified_{name}");
        assert_twins(&main, &[("lib_a", lib)], &[(&name, &body, *want)]);
    }
    let std = "let o{: Bag} = bag()\n o.ids.insert(1, string.string_len(\"abcde\"))\n return o.ids.length * 100 + o.ids.get(1)";
    let main = format!("import std.string\n{}", decls(""));
    assert_twins(&main, &[], &[("qualified_std", std, 105)]);
}

/// The block of the hidden names stands where the statement stood.
#[test]
fn a_place_with_a_call_is_kept_in_every_body() {
    let start = "let c: C = C { n: 0 }\n let s = shelf()\n let o = bag()\n ";
    for (name, body, want) in [
        (
            "arm",
            "match c.n { 0 => s.ms[next(c)].insert(1, 7), _ => 0 }\n return s.ms[0].length * 100 + c.n",
            101,
        ),
        // The insert itself is the arm, and more statements follow.
        (
            "bare_arm",
            "match c.n { 0 => o.ids.insert(1, 7), _ => 0 }\n return o.ids.length * 100 + o.ids.get(1)",
            107,
        ),
        (
            "value",
            "let r: i64 = { s.ms[next(c)].insert(1, 7)\n 5 }\n return s.ms[0].length * 100 + r",
            105,
        ),
        (
            "while",
            "while c.n < 2 { s.ms[next(c)].insert(1, 7) }\n return s.ms[0].length * 100 + s.ms[1].length",
            101,
        ),
        (
            "nested",
            "s.ms[next(c)].insert({ pick(o).ids.insert(1, 7)\n 4 }, 7)\n return s.ms[0].get(4) * 100 + o.ids.length * 10 + c.n",
            711,
        ),
    ] {
        let body = format!("{start}{body}");
        assert_form(&decls(""), &format!("place_{name}"), &body, want);
    }
}

#[test]
fn a_statement_in_parentheses_is_kept() {
    let form = "let mut m{: map<i64, i64>} = mk()\n (m.insert(1, 7))\n ((m.insert(2, 8)))\n return m.length * 100 + 5";
    assert_twins(DECLS, &[], &[("paren", form, 205)]);
    let arm = "let c: i64 = 1\n let mut m = mk()\n match c { 1 => (m.insert(1, 7)), _ => (m.insert(2, 7)) }\n return m.length * 100 + m.get(1)";
    assert_form(DECLS, "paren_arm", arm, 107);
}

/// A function without a result, with `()` or with `unit`: the last statement and a `return` keep the insert,
/// and a caller that reads the value of the call gets the map.
#[test]
fn the_last_insert_of_a_function_without_a_result_is_kept() {
    let place = [
        ("field", "o.b.ids.insert(1, 7)"),
        ("call", "pick(o.b).ids.insert(1, 7)"),
        ("index", "picks(s).ms[next(c)].insert(1, 7)"),
    ];
    for (tag, result) in [
        ("none", ""),
        ("tuple", " -> ()"),
        ("tuple_alias", " -> Nothing"),
        ("unit", " -> unit"),
        ("unit_alias", " -> Done"),
    ] {
        for (at, call) in place {
            for (shape, body) in [
                ("tail", call.to_string()),
                ("paren", format!("({call})")),
                ("return", format!("return {call}")),
                ("if", format!("if o.n < 5 {{ {call} }}")),
                ("arm", format!("match c.n {{ 0 => {call}, _ => mk() }}")),
            ] {
                let put = format!(
                    "type Nothing = ()\ntype Done = unit\nfn put(o: Out, s: Shelf){result} {{ let c: C = C {{ n: 0 }}\n {body} }}\n"
                );
                let start = "let o: Out = Out { b: bag(), n: 1 }\n let s = shelf()\n ";
                let kept = "(o.b.ids.length + s.ms[0].length) * 100";
                let name = format!("end_{tag}_{at}_{shape}");
                let unread = format!("{start}put(o, s)\n return {kept} + 5");
                assert_form(&decls(&put), &name, &unread, 105);
                let read = format!(
                    "{start}let m: map<i64, i64> = put(o, s)\n return {kept} + m.length * 5"
                );
                // An `if` without an `else` gives no value: with a written `()` the read is refused,
                // with no written result the way without a value is a warning.
                if shape == "if" {
                    let main = program(&decls(&put), &read, 105, false);
                    let name = format!("{name}_read");
                    if !result.is_empty() {
                        assert_refused(&name, &main, &[], &["E2001"]);
                        continue;
                    }
                    let (status, said) = check(&name, &main, &[]);
                    assert!(status == 0 && said.contains("no_value"), "{name}: {said}");
                }
                assert_form(&decls(&put), &format!("{name}_read"), &read, 105);
            }
        }
    }
    for body in ["m.insert(1, 7)", "return m.insert(1, 7)"] {
        let put = format!("fn put() -> () {{ let m = mk()\n {body} }}\n");
        let read = "let m: map<i64, i64> = put()\n return m.length * 100 + m.get(1)";
        let name = format!("end_name_{}", body.len());
        assert_form(&decls(&put), &name, read, 107);
    }
}

/// A function with a result: its last insert is kept, and it is its value. A call used as a statement
/// was right for `o: Bag`, whatever the declared result.
#[test]
fn the_last_insert_of_a_function_with_a_result_is_kept() {
    let ids = ("map<i64, i64>", "o.ids", "o.ids.insert(1, five())");
    let tags = ("set<i64>", "o.tags", "o.tags.add(five())");
    for (at, (ty, place, call)) in [("map", ids), ("set", tags)] {
        for (shape, body) in [
            ("tail", call.to_string()),
            ("return", format!("return {call}")),
            (
                "if",
                format!("if o.xs.length < 5 {{ {call} }} else {{ {place} }}"),
            ),
            (
                "arm",
                format!("match o.xs.length {{ 0 => {{ {call} }} _ => {{ {place} }} }}"),
            ),
        ] {
            let put = format!(
                "fn five() -> i64 {{ return 5 }}\nfn put(q: Bag) -> {ty} {{ let o = pick(q)\n {body} }}\n"
            );
            let read = format!(
                "let o = bag()\n let m: {ty} = put(o)\n return {place}.length * 100 + m.length * 10 + 5"
            );
            assert_form(&decls(&put), &format!("result_{at}_{shape}"), &read, 115);
        }
        for result in [ty, "i64", "Bag"] {
            for value in ["five()", "7"] {
                let call = call.replace("five()", value);
                let put = format!(
                    "fn five() -> i64 {{ return 5 }}\nfn put(o: Bag) -> {result} {{ {call} }}\n"
                );
                let body = format!("let o = bag()\n put(o)\n return {place}.length * 100 + 5");
                let name = format!("dropped_{at}_{}_{}", &result[..3], value.len());
                assert_form(&decls(&put), &name, &body, 105);
            }
        }
    }
}

#[test]
fn an_insert_through_a_borrow_is_kept() {
    let put = "fn put(r: &Bag) -> i64 { r.ids.insert(1, 7)\n return 0 }\n";
    let body = "let o = bag()\n let r: i64 = put(&o)\n return o.ids.length * 100 + o.ids.get(1)";
    assert_form(&decls(put), "borrow", body, 107);
}

/// The struct of an element of a fixed-size array is updated in place. A map as the element itself
/// has no store in a loop: that program was refused before, and it is still.
#[test]
fn an_element_of_a_fixed_array_in_a_loop() {
    let bags = "let bs: [Bag; 2] = [bag(), bag()]\n let mut n: i64 = 0\n \
         for i in 0..2 { bs[i].ids.insert(i, 7)\n n = n + 1 }\n ";
    let read = format!("{bags}return bs[0].ids.length * 100 + bs[1].ids.length + n");
    assert_form(DECLS, "fixed_struct", &read, 103);
    assert_form(DECLS, "fixed_struct_unread", &format!("{bags}return n"), 2);
    let maps = "fn score() -> i64 {\n let g: [map<i64, i64>; 2] = [mk(), mk()]\n \
         for i in 0..2 { g[i].insert(i, 7) }\n return 1\n}\n";
    let main = format!("{DECLS}{maps}");
    assert_refused("map_insert_fixed_map", &main, &[], &["E6009"]);
}

/// Two modules declare a `Bag`, and `main` imports the one whose field is a struct with an `insert`
/// of the program. The other one is there in both orders of the names.
#[test]
fn the_type_of_a_field_is_that_of_the_imported_struct() {
    let own = "pub struct Own { n: i64 }\npub struct Bag { ids: Own }\n\
         pub fn own_insert(o: Own, k: i64, v: i64) -> i64 { o.n = o.n + k * v  return 0 }\n\
         pub fn bag() -> Bag { return Bag { ids: Own { n: 0 } } }\n\
         pub fn seen(o: Bag) -> i64 { return o.ids.n }";
    let map = "pub struct Bag { ids: map<i64, i64> }\n\
         pub fn bag() -> Bag { let m: map<i64, i64> = {}  return Bag { ids: m } }\n\
         pub fn seen(o: Bag) -> i64 { return o.ids.length * 100 + o.ids.get(2) }";
    for (stem, used, other, want) in [("own_first", own, map, 14), ("map_first", map, own, 107)] {
        for (lib, far) in [("lib_a", "lib_z"), ("lib_z", "lib_a")] {
            let main = format!(
                "import {lib}\nfn put(o: Bag) -> i64 {{ o.ids.insert(2, 7)  return 0 }}\n\
                 fn score() -> i64 {{\n let o = {lib}.bag()\n let r: i64 = put(o)\n \
                 if {lib}.seen(o) == {want} {{ return 1 }}\n return 0\n}}\n"
            );
            let modules: Modules = &[(lib, used), (far, other)];
            assert_build(&format!("map_insert_{stem}_{lib}"), &main, modules, 1);
        }
    }
}
