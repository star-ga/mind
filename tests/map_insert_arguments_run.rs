// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `PLACE.insert(k, v)` as a statement whose arguments change the same map.
//!
//! In `o.ids.insert(1, put(o))` the function `put` inserts in `o.ids` too. Both entries stay: an
//! insert changes the map in place, and it replaces the value of a key that is there.
//!
//! An argument may also give the place another map, as `swap(o)` does with `o.ids = mk()`. To read
//! the map after it would change what a program computes, so such a statement stays as it was.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_insert_arguments_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::insert_forms::{DECLS, Form, OTHERS, PLACES, assert_form, assert_twins, program};
use common::project_parity::{assert_build, assert_refused};

/// Functions that change what they are given, and give a number.
const WRITERS: &str = "fn put(o: Bag) -> i64 { o.ids.insert(2, 7)  return 5 }
fn putt(o: Bag) -> i64 { o.tags.add(2)  return 5 }
fn putx(o: Bag) -> i64 { o.xs.push(2)  return 5 }
fn putx9(o: Bag) -> i64 { for i in 0..9 { o.xs.push(i) }\n return 5 }
fn fill(s: Shelf) -> i64 { s.ms[0].insert(2, 7)  return 5 }
fn fillr(s: Shelf) -> i64 { s.rows[0].push(2)  return 5 }
fn swapb(o: Out) -> i64 { o.b = bag()  return 5 }
fn swapx(o: Bag) -> i64 { o.xs = ar()  return 5 }
fn sq(o: Bag, n: i64) -> i64 {
    if o.ids.contains_key(n) == 1 { return o.ids.get(n) }
    let v: i64 = n * n
    o.ids.insert(n, v)
    return v
}
fn word(o: Bag) -> string { o.ids.insert(2, 7)  return \"abc\" }
fn small(o: Bag) -> u8 { o.ids.insert(2, 7)  return 200 }
fn point(o: Bag) -> P { o.ids.insert(2, 7)  return P { a: 3, b: 4 } }
struct P { a: i64, b: i64 }
struct Box { o: Bag, ws: map<string, i64>, us: map<i64, u8>, ps: map<i64, P> }
fn box() -> Box { return Box { o: bag(), ws: {}, us: {}, ps: {} } }
";

fn decls() -> String {
    format!("{DECLS}{PLACES}{WRITERS}")
}

/// The number of entries, that of the argument and that of the statement.
const FIELDS: &[Form] = &[
    (
        "value",
        "let o{: Bag} = bag()\n o.ids.insert(1, put(o))\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)",
        275,
    ),
    (
        "key",
        "let o{: Bag} = bag()\n o.ids.insert(put(o), 1)\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(5)",
        271,
    ),
    (
        "both",
        "let o{: Bag} = bag()\n o.ids.insert(put(o), put(o))\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(5)",
        275,
    ),
    (
        "set",
        "let o{: Bag} = bag()\n o.tags.add(putt(o))\n return o.tags.length * 100 + o.tags.contains(2) * 10 + o.tags.contains(5)",
        211,
    ),
    (
        "loop",
        "let o{: Bag} = bag()\n for i in 10..12 { o.ids.insert(i, put(o)) }\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(11)",
        375,
    ),
    (
        "memo",
        "let o{: Bag} = bag()\n o.ids.insert(8, sq(o, 3) + 1)\n return o.ids.length * 100 + o.ids.get(3) * 10 + o.ids.get(8)",
        300,
    ),
    (
        "memo_deep",
        "let o{: Out} = Out { b: bag(), n: 1 }\n o.b.ids.insert(8, sq(o.b, 3) + 1)\n return o.b.ids.length * 100 + o.b.ids.get(3) * 10 + o.b.ids.get(8)",
        300,
    ),
    (
        "element",
        "let s{: Shelf} = shelf()\n s.ms[0].insert(1, fill(s))\n return s.ms[0].length * 100 + s.ms[0].get(2) * 10 + s.ms[0].get(1)",
        275,
    ),
    (
        "behind_call",
        "let o{: Bag} = bag()\n pick(o).ids.insert(1, put(o))\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)",
        275,
    ),
    (
        "block",
        "let o{: Bag} = bag()\n o.ids.insert(1, { put(o)\n 5 })\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)",
        275,
    ),
    // The map of the call is the map of the field: both inserts stay.
    (
        "map_of_call",
        "let o{: Bag} = bag()\n give(o).insert(1, put(o))\n return o.ids.length * 100 + 5",
        205,
    ),
];

/// The arguments run in the written order, each one after the parts of the place.
const ORDER: &[Form] = &[
    (
        "name",
        "let mut n: i64 = 1\n let o{: Bag} = bag()\n o.ids.insert(n, { n = 5\n 7 })\n return o.ids.length * 100 + o.ids.get(1) * 10 + n",
        175,
    ),
    (
        "name_of_map",
        "let mut n: i64 = 1\n let mut m{: map<i64, i64>} = mk()\n m.insert(n, { n = 5\n 7 })\n return m.length * 100 + m.get(1) * 10 + n",
        175,
    ),
    (
        "name_and_call",
        "let mut n: i64 = 1\n let o{: Bag} = bag()\n o.ids.insert(n, { n = 3\n put(o) })\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)",
        275,
    ),
    (
        "length",
        "let o{: Bag} = bag()\n o.ids.insert(o.ids.length + 1, put(o))\n return o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)",
        275,
    ),
    (
        "index",
        "let mut i: i64 = 0\n let s{: Shelf} = shelf()\n s.ms[i].insert(1, { i = 1\n 7 })\n return s.ms[0].length * 100 + s.ms[0].get(1)",
        107,
    ),
    (
        "owner_field",
        "let o{: Out} = Out { b: bag(), n: 1 }\n o.b.ids.insert(1, swapb(o))\n return o.b.ids.length * 100 + 5",
        5,
    ),
    // The argument gives the field another array: the insert goes into the old one.
    (
        "turned_array",
        "let s{: Shelf} = shelf()\n s.ms[0].insert(1, turn(s))\n return s.ms[0].length * 100 + 5",
        5,
    ),
    // An append of std in the argument is an insert in the same map.
    (
        "append",
        "let mut m{: map<i64, i64>} = mk()\n m.insert(1, { map_insert(m, 2, 7)\n 5 })\n return m.length * 100 + m.get(1) * 10 + m.get(2)",
        257,
    ),
];

/// A `push` changes the array in place, also one that an argument takes out of the field.
const ARRAYS: &[Form] = &[
    (
        "push",
        "let o{: Bag} = bag()\n o.xs.push(putx(o))\n return o.xs.length * 100 + o.xs[0] * 10 + o.xs[1]",
        225,
    ),
    // More elements than the first capacity.
    (
        "push_many",
        "let o{: Bag} = bag()\n o.xs.push(putx9(o))\n return (o.xs.length - 9) * 100 + o.xs[8] * 10 + o.xs[9]",
        185,
    ),
    (
        "push_element",
        "let s{: Shelf} = shelf()\n s.rows[0].push(fillr(s))\n return s.rows[0].length * 100 + s.rows[0][0] * 10 + s.rows[0][1]",
        225,
    ),
    (
        "push_old_array",
        "let o{: Bag} = bag()\n o.xs.push(swapx(o))\n return o.xs.length * 100 + 5",
        5,
    ),
];

/// The hidden name of an argument keeps its type.
const TYPES: &[Form] = &[
    (
        "string_key",
        "let q{: Box} = box()\n q.ws.insert(word(q.o), 7)\n return q.o.ids.length * 100 + q.ws.get(\"abc\")",
        107,
    ),
    (
        "u8",
        "let q{: Box} = box()\n q.us.insert(1, small(q.o))\n let r: u8 = q.us.get(1)\n return q.o.ids.length * 10 + (r as i64)",
        210,
    ),
    (
        "struct",
        "let q{: Box} = box()\n q.ps.insert(1, point(q.o))\n let r: P = q.ps.get(1)\n return q.o.ids.length * 100 + r.a * 10 + r.b",
        134,
    ),
];

#[test]
fn an_insert_that_an_argument_makes_is_kept() {
    assert_twins(&decls(), &[], FIELDS);
}

#[test]
fn the_arguments_run_in_the_written_order() {
    assert_twins(&decls(), &[], ORDER);
}

#[test]
fn a_push_that_an_argument_makes_is_kept() {
    assert_twins(&decls(), &[], ARRAYS);
}

#[test]
fn an_argument_keeps_its_type() {
    assert_twins(&decls(), &[], TYPES);
}

/// `swap` gives the field another map and `swape` the element.
const REPLACERS: &str = "fn swap(o: Bag) -> i64 { o.ids = mk()  return 5 }
fn swape(s: Shelf) -> i64 { s.ms[0] = mk()  return 5 }
fn half(n: i64) -> i64 { return n + 1 }
fn raw(p: i64) -> i64 { return swap(p) }
";

/// A statement whose arguments may give the place another map: its number without a written type
/// and with it. These are the numbers of the release before the change.
const DOUBT: &[(&str, &str, i64, i64)] = &[
    (
        "call_field",
        "let o{: Bag} = bag()\n o.ids.insert(1, swap(o))\n return o.ids.length * 100 + 5",
        5,
        105,
    ),
    (
        "call_element",
        "let s{: Shelf} = shelf()\n s.ms[0].insert(1, swape(s))\n return s.ms[0].length * 100 + 5",
        5,
        105,
    ),
    (
        "block_field",
        "let o{: Bag} = bag()\n o.ids.insert(1, { o.ids = mk()\n 5 })\n return o.ids.length * 100 + 5",
        5,
        105,
    ),
    (
        "block_element",
        "let s{: Shelf} = shelf()\n s.ms[0].insert(1, { s.ms[0] = mk()\n 5 })\n return s.ms[0].length * 100 + 5",
        5,
        105,
    ),
    (
        "block_variable",
        "let mut m{: map<i64, i64>} = mk()\n m.insert(1, { m = mk()\n 5 })\n return m.length * 100 + 5",
        5,
        105,
    ),
    (
        "cast",
        "let o{: Bag} = bag()\n o.ids.insert(1, raw(o as i64))\n return o.ids.length * 100 + 5",
        5,
        105,
    ),
    (
        "owner",
        "let mut o{: Bag} = bag()\n let q: Bag = o\n o.ids.insert(1, { o = bag()\n 7 })\n return q.ids.length * 100 + q.ids.get(1) * 10 + o.ids.length",
        170,
        170,
    ),
];

#[test]
fn an_argument_that_may_give_another_map_leaves_the_statement_as_it_was() {
    let decls = format!("{DECLS}{PLACES}{REPLACERS}");
    for (name, body, without, with) in DOUBT {
        assert_form(&decls, &format!("doubt_{name}"), body, *without);
        let typed = program(&decls, body, *with, true);
        assert_build(&format!("map_insert_doubt_{name}_typed"), &typed, &[], 1);
    }
    // A helper that gets only numbers reaches no map: the insert is kept.
    let numbers = "let o{: Bag} = bag()\n o.ids.insert(1, half(4))\n return o.ids.length * 100 + 5";
    assert_twins(&decls, &[], &[("numbers", numbers, 105)]);
}

/// `vec_set` stores an element too. No other store of the module is there to hold the insert back.
#[test]
fn a_vec_set_in_an_argument_leaves_the_statement_as_it_was() {
    let decls = format!("{DECLS}{PLACES}");
    let body = "let s{: Shelf} = shelf()\n s.ms[0].insert(1, { vec_set(s.ms, 0, mk())\n 5 })\n return s.ms[0].length * 100 + 5";
    assert_form(&decls, "doubt_vec_set", body, 5);
    let typed = program(&decls, body, 105, true);
    assert_build("map_insert_doubt_vec_set_typed", &typed, &[], 1);
}

#[test]
fn each_other_way_to_give_the_place_a_map_leaves_the_statement_as_it_was() {
    for (name, extra, body, want) in OTHERS {
        let decls = format!("{DECLS}{PLACES}{extra}\n");
        assert_form(&decls, &format!("other_{name}"), body, *want);
    }
}

/// A function of another file may give the field another map: nothing here can tell.
#[test]
fn a_function_of_another_file_leaves_the_statement_as_it_was() {
    let lib = "pub struct Lb { ids: map<i64, i64> }\n\
         pub fn lmk() -> map<i64, i64> { let m: map<i64, i64> = {}  return m }\n\
         pub fn lbag() -> Lb { return Lb { ids: lmk() } }\n\
         pub fn lswap(o: Lb) -> i64 { o.ids = lmk()  return 5 }";
    let body = "let o{: Lb} = lib_a.lbag()\n o.ids.insert(1, lib_a.lswap(o))\n return o.ids.length * 100 + 5";
    for typed in [false, true] {
        let main = program("import lib_a\n", body, 5, typed);
        let stem = format!("map_insert_doubt_other_file_{typed}");
        assert_build(&stem, &main, &[("lib_a", lib)], 1);
    }
}

/// An argument that is a block with an insert of its own. With a written type on the name it is
/// refused, as before.
#[test]
fn an_insert_in_a_block_of_an_argument_is_kept() {
    let map = "m.length * 100 + m.get(2) * 10 + m.get(1)";
    let field = "o.ids.length * 100 + o.ids.get(2) * 10 + o.ids.get(1)";
    for (name, statement, end) in [
        ("own", "m.insert(1, { m.insert(2, 7)\n 5 })", map),
        (
            "own_if",
            "m.insert(1, if c > 0 { m.insert(2, 7)\n 5 } else { 6 })",
            map,
        ),
        (
            "own_field",
            "o.ids.insert(1, { o.ids.insert(2, 7)\n 5 })",
            field,
        ),
    ] {
        let body = format!(
            "let c: i64 = 1\n let mut m = mk()\n let o = bag()\n {statement}\n return {end}"
        );
        assert_form(&decls(), &format!("block_{name}"), &body, 275);
    }
    let typed =
        "let mut m: map<i64, i64> = mk()\n m.insert(1, { m.insert(2, 7)\n 5 })\n return m.length";
    let main = program(DECLS, typed, 2, false);
    assert_refused("map_insert_block_typed", &main, &[], &["E2300"]);
}
