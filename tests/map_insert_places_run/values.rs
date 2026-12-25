// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A mutator as the last statement of a function, and one that is written as an assignment.

use super::{assert_form, assert_refused, decls, program};

/// The caller that drops the value was right, and the one that reads it got no map.
#[test]
fn the_place_is_the_value_of_a_function_that_ends_with_a_mutator() {
    for (at, ty, place, call) in [
        ("map", "map<i64, i64>", "o.ids", "o.ids.insert(1, 7)"),
        ("set", "set<i64>", "o.tags", "o.tags.add(7)"),
        ("array", "array<i64>", "o.xs", "o.xs.push(7)"),
        (
            "index",
            "map<i64, i64>",
            "s.ms[0]",
            "s.ms[next(c)].insert(1, 7)",
        ),
    ] {
        for (shape, body) in [
            ("tail", call.to_string()),
            ("if", format!("if c.n < 5 {{ {call} }} else {{ {place} }}")),
            (
                "arm",
                format!("match c.n {{ 0 => {{ {call} }} _ => {{ {place} }} }}"),
            ),
        ] {
            let put = format!("fn put(o: Bag, s: Shelf, c: C) -> {ty} {{ {body} }}\n");
            // A match gives no array.
            if (at, shape) == ("array", "arm") {
                continue;
            }
            let start = "let o = bag()\n let s = shelf()\n let c = C { n: 0 }\n ";
            let read = format!(
                "{start}let r: {ty} = put(o, s, c)\n return {place}.length * 100 + r.length"
            );
            assert_form(
                &decls(&put),
                &format!("value_{at}_{shape}_read"),
                &read,
                101,
            );
            let dropped = format!("{start}put(o, s, c)\n return {place}.length * 100 + 5");
            assert_form(
                &decls(&put),
                &format!("value_{at}_{shape}_drop"),
                &dropped,
                105,
            );
        }
    }
    // An array of a parameter, and a map in parentheses.
    for (ty, new, call) in [
        ("array<i64>", "ar()", "m.push(7)"),
        ("map<i64, i64>", "mk()", "(m.insert(1, 7))"),
    ] {
        let put = format!("fn put(m: {ty}) -> {ty} {{ {call} }}\n");
        let read = format!("let m = {new}\n let r = put(m)\n return m.length * 100 + r.length");
        assert_form(&decls(&put), &format!("value_{}", call.len()), &read, 101);
    }
}

/// `b.ids = b.ids.insert(1, 7)` stores the map in its own place, also behind the name of a loop.
#[test]
fn a_written_update_of_a_loop_name_is_kept() {
    for (at, update, read, want) in [
        ("map", "b.ids = b.ids.insert(1, 7)", "ids", 101),
        ("push", "b.xs = b.xs.push(7)", "xs", 101),
    ] {
        let body = format!(
            "let bs: array<Bag> = [bag(), bag()]\n for b in bs {{ {update} }}\n \
             return bs[0].{read}.length * 100 + bs[1].{read}.length"
        );
        assert_form(&decls(""), &format!("written_{at}"), &body, want);
    }
}

/// A mutator in a block or in parentheses is a statement like the bare one.
#[test]
fn a_mutator_in_a_block_or_in_parentheses_is_kept() {
    for (at, start, statement, read, want) in [
        (
            "block_push",
            "let mut v: array<i64> = []",
            "{ v.push(i); }",
            "v.length",
            100,
        ),
        (
            "block_field",
            "let s: Bag = bag()",
            "{ s.xs.push(i); }",
            "s.xs.length",
            100,
        ),
        (
            "block_set",
            "let mut s: set<i64> = {}",
            "{ s.add(i); }",
            "s.length",
            100,
        ),
        (
            "block_if",
            "let mut v: array<i64> = []",
            "if i > 50 { { v.push(i); } } else { { v.push(0); } }",
            "v.length",
            100,
        ),
        (
            "paren_push",
            "let mut v: array<i64> = []",
            "(v.push(i));",
            "v.length",
            100,
        ),
        (
            "paren_field",
            "let s: Bag = bag()",
            "(s.ids.insert(i, 7));",
            "s.ids.length",
            100,
        ),
    ] {
        let body = format!("{start}\n for i in 0..100 {{ {statement} }}\n return {read}");
        assert_form(&decls(""), at, &body, want);
    }
}

/// No line gives the declared number: the caller may drop the call, and it may not read it.
#[test]
fn a_function_that_ends_with_a_mutator_has_no_number() {
    for (at, end) in [
        ("tail", "v.push(1)"),
        ("block", "{ v.push(1); }"),
        (
            "if",
            "if v.length > 5 { v.push(1); } else { { v.push(2); } }",
        ),
        (
            "arm",
            "match v.length { 0 => { v.push(1); } _ => { v.push(2); } }",
        ),
    ] {
        let grow = decls(&format!("fn grow(v: array<i64>) -> i64 {{ {end} }}\n"));
        let dropped = "let v = ar()\n grow(v)\n if v.length > 0 { grow(v) }\n \
             let n: i64 = { grow(v)\n 5 }\n return v.length * 100 + n";
        assert_form(&grow, &format!("number_{at}_drop"), dropped, 305);
        // A caller without a result ends with the call, and nothing reads `r`.
        let end_of =
            format!("{grow}type Done = unit\nfn put(v: array<i64>) -> Done {{ grow(v) }}\n");
        let bound = "let v = ar()\n put(v)\n let r: i64 = grow(v)\n return v.length * 100 + 5";
        assert_form(&end_of, &format!("number_{at}_unread"), bound, 205);
        // Nor does a function that ends with the call give a number.
        let two = format!("{grow}fn two(v: array<i64>) -> i64 {{ grow(v) }}\n");
        let twice = "let v = ar()\n two(v)\n return v.length * 100 + 5";
        assert_form(&two, &format!("number_{at}_two"), twice, 105);
        let main = program(&two, "return two(ar())", 0, false);
        assert_refused(
            &format!("map_insert_number_{at}_two"),
            &main,
            &[],
            &["`two(...)`"],
        );
        for (use_at, read) in [
            ("let", "let v = ar()\n let r = grow(v)\n return r"),
            ("operand", "let v = ar()\n return grow(v) + 1"),
            ("block", "let v = ar()\n let r = { grow(v) }\n return r"),
        ] {
            let main = program(&grow, read, 0, false);
            let stem = format!("map_insert_number_{at}_{use_at}");
            assert_refused(&stem, &main, &[], &["E2300", "`grow(...)` ends with one"]);
        }
    }
}

/// The receiver has no written type, or it stands in a region: nothing reads the call back.
#[test]
fn a_number_is_no_map_behind_an_inferred_name_or_a_region() {
    for (at, end) in [
        ("field", "let o = bag()\n o.ids.insert(n, 7)"),
        (
            "if",
            "let mut m = mk()\n if n > 0 { m.insert(1, 7) } else { m.insert(2, 8) }",
        ),
        (
            "region",
            "let mut m: map<i64, i64> = {}\n region { m.insert(n, 7) }",
        ),
    ] {
        let put = decls(&format!("fn put(n: i64) -> i64 {{ {end} }}\n"));
        let main = program(&put, "return put(1)", 0, false);
        assert_refused(
            &format!("map_insert_inferred_{at}"),
            &main,
            &[],
            &["E2300", "`put(...)`"],
        );
        assert_form(&put, &format!("inferred_{at}"), "put(1)\n return 5", 5);
    }
    // A method of the program gives its number.
    let own = "struct Own { n: i64 }\nfn own_insert(o: Own, k: i64) -> i64 { o.n = k  return 3 }\n\
         fn put(o: Own) -> i64 { o.insert(4) }\n";
    let read = "let o = Own { n: 0 }\n return put(o) * 10 + o.n";
    assert_form(&decls(own), "own_method", read, 34);
}
