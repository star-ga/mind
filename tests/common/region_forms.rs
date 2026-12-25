// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Programs of `tests/map_region_run.rs`: their declarations, and the forms that have a twin.
#![allow(dead_code)]

pub const DECLS: &str = "struct P { x: i64 }
struct Bag { ids: map<i64, i64>, n: i64 }
struct Many { ids: array<map<i64, i64>> }
struct Recs { ps: map<i64, P>, n: i64 }
struct Own { n: i64 }
enum E { A(i64), B }
fn mk() -> map<i64, i64> { let m: map<i64, i64> = {}  return m }
fn recs() -> map<i64, P> { let m: map<i64, P> = {}  return m }
fn bag() -> Bag { return Bag { ids: mk(), n: 0 } }
fn put(o: Bag) -> i64 { o.ids.insert(2, 7)  return 5 }
fn own_insert(o: Own, k: i64, v: i64) -> i64 { o.n = o.n + k * v  return 0 }
fn same(p: P) -> P { return p }
fn into(m: map<i64, i64>) -> i64 { region { m.insert(1, 6)
 m.insert(2, 7) }
 return m.length * 100 + m.get(2) }
fn fill() -> i64 { let mut i: i64 = 0
 let mut s: i64 = 0
 while i < 100 { let p: P = P { x: 9999 }
 let q: (i64, i64, i64, i64) = (7777, 7777, 7777, 7777)
 s = s + p.x + q.0
 i = i + 1 }
 return s - s }
";

/// The name of a form, its statements and the number that they return.
pub type Form = (&'static str, &'static str, i64);

/// The map or the set is a name of the region.
pub const INNER: &[Form] = &[
    (
        "map",
        "let mut r: i64 = 0\n region { let mut m: map<i64, i64> = {}\n m.insert(1, 10)\n m.insert(2, 20)\n r = m.length * 100 + m.get(2) }\n return r",
        220,
    ),
    (
        "map_string",
        "let mut r: i64 = 0\n region { let mut m: map<string, i64> = {}\n m.insert(\"a\", 10)\n m.insert(\"b\", 20)\n r = m.length * 100 + m.get(\"b\") }\n return r",
        220,
    ),
    (
        "set",
        "let mut r: i64 = 0\n region { let mut s: set<i64> = {}\n s.add(4)\n s.insert(5)\n r = s.length * 10 + s.contains(5) }\n return r",
        21,
    ),
    (
        "set_string",
        "let mut r: i64 = 0\n region { let mut s: set<string> = {}\n s.add(\"x\")\n s.add(\"y\")\n r = s.length * 10 + s.contains(\"y\") }\n return r",
        21,
    ),
    (
        "untyped",
        "let mut r: i64 = 0\n region { let mut m = mk()\n m.insert(1, 7)\n r = m.length * 100 + m.get(1) }\n return r",
        107,
    ),
    // More entries than the first capacity.
    (
        "for",
        "let mut r: i64 = 0\n region { let mut m: map<i64, i64> = {}\n for i in 0..9 { m.insert(i, i) }\n r = m.length * 100 + m.get(8) }\n return r",
        908,
    ),
    (
        "if",
        "let mut r: i64 = 0\n region { let mut m: map<i64, i64> = {}\n if r == 0 { m.insert(1, 7) } else { m.insert(1, 8) }\n r = m.length * 100 + m.get(1) }\n return r",
        107,
    ),
    (
        "match",
        "let mut r: i64 = 0\n region { let mut m: map<i64, i64> = {}\n match r { 0 => { m.insert(1, 7) } _ => { m.insert(1, 8) } }\n r = m.length * 100 + m.get(1) }\n return r",
        107,
    ),
    (
        "region_in_region",
        "let mut r: i64 = 0\n region { region { let mut m: map<i64, i64> = {}\n m.insert(1, 7)\n r = m.length * 100 + m.get(1) } }\n return r",
        107,
    ),
    (
        "region_in_loop",
        "let mut r: i64 = 0\n for i in 0..3 { region { let mut m: map<i64, i64> = {}\n m.insert(i, 100 + 5 * i + 2)\n r = r + m.get(i) } }\n return r",
        321,
    ),
    (
        "field",
        "let mut r: i64 = 0\n region { let mut o: Bag = bag()\n o.ids.insert(1, 7)\n r = o.ids.length * 100 + o.ids.get(1) }\n return r",
        107,
    ),
    // The region frees the record, and the map ends with it.
    (
        "record",
        "let mut r: i64 = 0\n region { let mut m: map<i64, P> = {}\n m.insert(1, P { x: 7 })\n let p: P = m.get(1)\n r = m.length * 100 + p.x }\n return r",
        107,
    ),
];

/// The map or the set lives longer than the region.
pub const OUTER: &[Form] = &[
    (
        "map",
        "let mut m: map<i64, i64> = {}\n region { m.insert(1, 10)\n m.insert(2, 20) }\n let z: i64 = fill()\n return m.length * 100 + m.get(2) + z",
        220,
    ),
    (
        "grow",
        "let mut m: map<i64, i64> = {}\n region { for i in 0..9 { m.insert(i, i + 1) } }\n let z: i64 = fill()\n return m.length * 100 + m.get(8) + z",
        909,
    ),
    (
        "set",
        "let mut s: set<i64> = {}\n region { s.add(4)\n s.add(5) }\n let z: i64 = fill()\n return s.length * 10 + s.contains(5) + z",
        21,
    ),
    (
        "map_string",
        "let mut m: map<string, i64> = {}\n region { m.insert(\"a\", 10)\n m.insert(\"b\", 20) }\n let z: i64 = fill()\n return m.length * 100 + m.get(\"b\") + z",
        220,
    ),
    (
        "built_string",
        "let mut m: map<i64, string> = {}\n region { let b: string = string_push_str(\"ab\", \"cd\")\n m.insert(1, b) }\n let z: i64 = fill()\n return m.length * 100 + string_len(m.get(1)) + z",
        104,
    ),
    (
        "field",
        "let mut o: Bag = bag()\n region { o.ids.insert(1, 7) }\n let z: i64 = fill()\n return o.ids.length * 100 + o.ids.get(1) + z",
        107,
    ),
    (
        "element",
        "let mut b: Many = Many { ids: [{}, {}] }\n region { if b.ids.length > 1 { b.ids[0].insert(1, 10) } }\n let z: i64 = fill()\n return b.ids[0].length * 100 + b.ids[0].get(1) + z",
        110,
    ),
    (
        "beside_a_number",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 5 }\n let z: i64 = fill()\n return m.length * 100 + m.get(1) + r + z",
        112,
    ),
    (
        "two_maps",
        "let mut m: map<i64, i64> = {}\n let mut n: map<i64, i64> = {}\n region { m.insert(1, 7)\n n.insert(1, 1) }\n let z: i64 = fill()\n return (m.length + n.length) * 100 + m.get(1) + n.get(1) + z",
        208,
    ),
    (
        "loop",
        "let mut m: map<i64, i64> = {}\n let mut i: i64 = 0\n while i < 5 { region { m.insert(i, i)\n i = i + 1 } }\n let z: i64 = fill()\n return m.length * 100 + i + z",
        505,
    ),
    (
        "break",
        "let mut m: map<i64, i64> = {}\n let mut i: i64 = 0\n while i < 9 { region { m.insert(i, i)\n i = i + 1\n if i == 3 { break } } }\n return m.length * 100 + i",
        303,
    ),
    (
        "continue",
        "let mut m: map<i64, i64> = {}\n let mut n: i64 = 0\n for i in 0..5 { region { m.insert(i, i)\n if i == 2 { continue }\n n = n + 1 } }\n return m.length * 100 + n",
        504,
    ),
    (
        "region_in_region",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n region { m.insert(2, 8)\n r = 1 } }\n let z: i64 = fill()\n return m.length * 100 + m.get(2) * r + z",
        208,
    ),
    (
        "hidden_name",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 4\n let m: i64 = 9\n let q: i64 = m }\n return m.length * 100 + r",
        104,
    ),
    (
        "parameter",
        "let e: map<i64, i64> = {}\n return into(e)",
        207,
    ),
    // The record is older than the region, so its end does not free it.
    (
        "older_record",
        "let mut m: map<i64, P> = {}\n let p: P = P { x: 7 }\n region { m.insert(1, p) }\n let z: i64 = fill()\n let g: P = m.get(1)\n return m.length * 100 + g.x + z",
        107,
    ),
];

/// An insert changes the map itself, also for a key that is there, and each name of the map sees
/// it. 0.10.6 gave another value here than for the same insert outside of the region.
pub const CHANGED_SINCE: &[Form] = &[
    (
        "same_key",
        "let mut m: map<i64, i64> = {1: 10}\n region { m.insert(1, 99) }\n return m.get(1)",
        99,
    ),
    (
        "alias",
        "let mut m: map<i64, i64> = {}\n m.insert(1, 1)\n let n: map<i64, i64> = m\n region { m.insert(2, 2) }\n return m.length * 100 + n.length",
        202,
    ),
];

/// The region stands in a loop, and each round gives its values to the next one.
pub const LOOPS: &[Form] = &[
    (
        "record_beside_a_number",
        "let mut m: map<i64, P> = {}\n let mut r: i64 = 0\n for i in 0..4 { region { let p: P = P { x: i }\n m.insert(i, p)\n r = r + p.x } }\n let z: i64 = fill()\n let h: P = m.get(3)\n return m.length * 100 + r * 10 + h.x + z",
        463,
    ),
    (
        "two_records",
        "let mut m: map<i64, P> = {}\n let mut n: map<i64, P> = {}\n for i in 0..3 { region { let p: P = P { x: i }\n let q: P = P { x: p.x + 1 }\n m.insert(i, p)\n n.insert(i, q) } }\n let z: i64 = fill()\n let g: P = m.get(2)\n let h: P = n.get(2)\n return (m.length + n.length) * 100 + g.x * 10 + h.x + z",
        623,
    ),
    (
        "insert_and_append",
        "let mut s: String = \"ab\"\n let mut m: map<i64, i64> = {}\n let mut i: i64 = 0\n while i < 3 { region { string_push_byte(s, 99)\n m.insert(i, i)\n i = i + 1 } }\n return string_len(s) * 100 + m.length * 10 + i",
        533,
    ),
    (
        "three_exits",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n let mut i: i64 = 0\n while i < 4 { region { m.insert(i, i)\n r = r + i\n i = i + 1 } }\n return m.length * 100 + r * 10 + i",
        464,
    ),
    (
        "for_in_an_array",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n let a: array<i64> = [3, 4, 5]\n for x in a { region { m.insert(x, x)\n r = r + x } }\n return m.length * 100 + r",
        312,
    ),
    (
        "match_arm",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..4 { match i { 2 => { region { m.insert(i, 7)\n r = r + 1 } } _ => { region { m.insert(i, 8)\n r = r + 10 } } } }\n return m.length * 100 + r + m.get(2)",
        438,
    ),
    (
        "two_regions",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..3 { region { m.insert(i, 1)\n r = r + 1 }\n region { m.insert(i + 10, 2)\n r = r + m.length } }\n return m.length * 100 + r",
        615,
    ),
    (
        "region_in_region",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..3 { region { region { m.insert(i, i)\n r = r + 1 }\n r = r + m.length } }\n return m.length * 100 + r",
        309,
    ),
    (
        "return",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..9 { region { m.insert(i, i)\n r = r + i\n if i == 3 { return m.length * 100 + r } } }\n return 0",
        406,
    ),
    (
        "loop_in_a_loop",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..2 { for j in 0..3 { region { m.insert(i * 10 + j, j)\n r = r + 1 } } }\n return m.length * 100 + r",
        606,
    ),
    (
        "loop_in_the_region",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..2 { region { let mut j: i64 = 0\n while j < 2 { m.insert(i * 10 + j, j)\n j = j + 1 }\n r = r + j } }\n return m.length * 100 + r",
        404,
    ),
    (
        "set",
        "let mut s: set<i64> = {}\n let mut k: i64 = 0\n while k < 3 { region { s.add(k)\n k = k + 1 } }\n return s.length * 10 + k",
        33,
    ),
    (
        "float",
        "let mut m: map<i64, i64> = {}\n let mut x: f64 = 0.5\n let mut r: i64 = 0\n for i in 0..3 { region { m.insert(i, i)\n x = x + 1.0 } }\n if x == 3.5 { r = 1 }\n return m.length * 100 + r",
        301,
    ),
    (
        "narrow",
        "let mut m: map<i64, i64> = {}\n let mut b: u8 = 240\n for i in 0..3 { region { m.insert(i, i)\n b = b + 2 } }\n return m.length * 100 + (b as i64)",
        546,
    ),
    (
        "bool",
        "let mut m: map<i64, i64> = {}\n let mut ok: bool = false\n let mut r: i64 = 0\n for i in 0..3 { region { m.insert(i, i)\n ok = i == 2 } }\n if ok { r = 1 }\n return m.length * 100 + r",
        301,
    ),
    (
        "break_out_of_two",
        "let mut m: map<i64, i64> = {}\n let mut i: i64 = 0\n while i < 9 { region { m.insert(i, i)\n region { i = i + 1\n m.insert(i + 20, 1)\n if i == 3 { break } } } }\n return m.length * 100 + i",
        603,
    ),
    (
        "unread",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n for i in 0..5 { region { m.insert(i, i)\n r = r + 1 } }\n return r",
        5,
    ),
];

/// The front refuses `source` with exactly the errors `codes`, sorted, and gives no program.
#[cfg(feature = "std-surface")]
pub fn assert_refused_codes(name: &str, source: &str, codes: &[&str]) {
    let options = libmind::pipeline::CompileOptions::default();
    let Err(error) = libmind::pipeline::compile_source(source, &options) else {
        panic!("{name}: not refused\n{source}");
    };
    let diagnostics = error.into_diagnostics(None);
    let mut found: Vec<&str> = diagnostics.iter().map(|d| d.code).collect();
    found.sort_unstable();
    assert_eq!(found, codes, "{name}\n{source}");
}

/// The one error of a record or tuple that leaves a region.
pub const REGION_ESCAPE: &[&str] = &["safety::region_escape"];
