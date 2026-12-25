// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The programs of `map_insert_untyped_run`, `map_insert_places_run` and
//! `map_insert_arguments_run`: one form, its number, and the type of a `let` in `{: T}`, kept or
//! left out.
#![allow(dead_code)]

use super::project_parity::{Modules, assert_build, assert_native_equal_or_refused};

pub const DECLS: &str = "struct Bag { ids: map<i64, i64>, xs: array<i64>, tags: set<i64> }
struct Out { b: Bag, n: i64 }
fn mk() -> map<i64, i64> { let m: map<i64, i64> = {}  return m }
fn mks() -> map<string, i64> { let m: map<string, i64> = {}  return m }
fn st() -> set<i64> { let s: set<i64> = {}  return s }
fn sts() -> set<string> { let s: set<string> = {}  return s }
fn ar() -> array<i64> { let a: array<i64> = []  return a }
fn bag() -> Bag { return Bag { ids: mk(), xs: ar(), tags: st() } }
";

/// The places behind an index or a call.
pub const PLACES: &str = "struct C { n: i64 }
struct Shelf { bs: array<Bag>, ms: array<map<i64, i64>>, rows: array<array<i64>>, ss: array<set<i64>>, ns: array<map<string, i64>> }
fn shelf() -> Shelf { return Shelf { bs: [bag(), bag()], ms: [mk(), mk()], rows: [ar(), ar()], ss: [st(), st()], ns: [mks()] } }
fn next(c: C) -> i64 { c.n = c.n + 1  return c.n - 1 }
fn pick(o: Bag) -> Bag { return o }
fn picks(s: Shelf) -> Shelf { return s }
fn bag_me(o: Bag) -> Bag { return o }
fn turn(s: Shelf) -> i64 { s.ms = [mk(), mk()]  return 0 }
fn give(o: Bag) -> map<i64, i64> { return o.ids }
";

/// The name of a form, its statements and the number that they return.
pub type Form<'a> = (&'a str, &'a str, i64);

/// Each way to give the place another map, and the number of the release before the change: its
/// receiver was evaluated first, so the insert went into the map that was there.
/// With a function `map_insert` of the program the insert is kept.
pub const OTHERS: &[(&str, &str, &str, i64)] = &[
    (
        "pop_push",
        "fn turnp(s: Shelf) -> i64 { s.ms.pop()  s.ms.push(mk())  return 5 }",
        "let s = shelf()\n s.ms[1].insert(1, turnp(s))\n return s.ms[1].length * 100 + 5",
        5,
    ),
    (
        "pop_push_set",
        "fn turnp(s: Shelf) -> i64 { s.ss.pop()  s.ss.push(st())  return 5 }",
        "let s = shelf()\n s.ss[1].add(turnp(s))\n return s.ss[1].length * 100 + 5",
        5,
    ),
    (
        "remove",
        "fn cut(s: Shelf) -> i64 { s.ms.remove(0)  return 5 }",
        "let s = shelf()\n s.ms[0].insert(1, cut(s))\n return s.ms[0].length * 100 + 5",
        5,
    ),
    (
        "pop_push_block",
        "",
        "let s = shelf()\n s.ms[1].insert(1, { s.ms.pop()\n s.ms.push(mk())\n 5 })\n return s.ms[1].length * 100 + 5",
        5,
    ),
    (
        "address",
        "fn poke(o: Bag) -> i64 { let m = mk()\n __mind_store_i64(o as i64, m as i64)\n return 5 }",
        "let o = bag()\n o.ids.insert(1, poke(o))\n return o.ids.length * 100 + 5",
        5,
    ),
    (
        "own_map_add",
        "struct Rec { m: Map, n: i64 }\nfn map_add(m: Map, k: i64) -> Map { return map_new() }\nfn swapm(o: Rec) -> i64 { o.m = o.m.add(3)  return 5 }",
        "let o = Rec { m: map_new(), n: 0 }\n o.m.insert(1, swapm(o))\n return map_len(o.m) * 100 + 5",
        5,
    ),
    (
        "own_map_push",
        "struct Rec { m: Map, n: i64 }\nfn map_push(m: Map, k: i64) -> Map { return map_new() }\nfn swapm(o: Rec) -> i64 { o.m = o.m.push(3)  return 5 }",
        "let o = Rec { m: map_new(), n: 0 }\n o.m.insert(1, swapm(o))\n return map_len(o.m) * 100 + 5",
        5,
    ),
    // The lowering calls the function of the program, and its number is no map.
    (
        "own_map_insert",
        "fn map_insert(m: map<i64, i64>, k: i64, v: i64) -> i64 { return k + v }",
        "let o = bag()\n o.ids.insert(1, 3)\n return o.ids.length + 5",
        6,
    ),
    (
        "own_map_insert_set",
        "fn map_insert(m: set<i64>, k: i64, v: i64) -> i64 { return k + v }",
        "let o = bag()\n o.tags.add(3)\n return o.tags.length + 5",
        6,
    ),
    // These change another array, or an array beside the place: the insert is kept.
    (
        "kept_pop",
        "",
        "let o = bag()\n o.xs.push(7)\n o.ids.insert(1, o.xs.pop())\n return o.ids.length * 100 + o.ids.get(1)",
        107,
    ),
    (
        "kept_pop_element",
        "",
        "let s = shelf()\n let o = bag()\n o.xs.push(7)\n s.ms[0].insert(1, o.xs.pop())\n return s.ms[0].length * 100 + s.ms[0].get(1)",
        107,
    ),
    (
        "kept_write",
        "",
        "let o = bag()\n o.xs.push(3)\n o.ids.insert(1, { o.xs[0] = 4\n 6 })\n return o.ids.length * 100 + o.ids.get(1) + o.xs[0]",
        110,
    ),
];

/// `body` with the types in `{: T}`, or without them.
fn spell(body: &str, typed: bool) -> String {
    let mut parts = body.split("{:");
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let (ty, rest) = part.split_once('}').expect("a closed type");
        if typed {
            out += &format!(":{ty}");
        }
        out += rest;
    }
    out
}

/// `score()` is 1 when the form returns `want`.
pub fn program(decls: &str, body: &str, want: i64, typed: bool) -> String {
    let body = spell(body, typed);
    format!(
        "{decls}fn form() -> i64 {{\n    {body}\n}}\nfn score() -> i64 {{\n    \
         if form() == {want} {{ return 1 }}\n    return 0\n}}\n"
    )
}

/// The build gives the number, the native build gives it or refuses the program by name.
pub fn assert_twins(decls: &str, modules: Modules, forms: &[Form]) {
    for (name, body, want) in forms {
        for typed in [true, false] {
            let stem = format!("map_insert_{name}_{typed}");
            let main = program(decls, body, *want, typed);
            assert_build(&stem, &main, modules, 1);
            assert_native_equal_or_refused(&format!("{stem}_native"), &main, modules);
        }
    }
}

/// The form without the written type.
pub fn assert_form(decls: &str, name: &str, body: &str, want: i64) {
    let main = program(decls, body, want, false);
    assert_build(&format!("map_insert_{name}"), &main, &[], 1);
}
