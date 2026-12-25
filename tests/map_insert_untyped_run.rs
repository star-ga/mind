// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `m.insert(k, v)`, `s.add(x)` and `a.push(x)` as statements, with and without a written type.
//!
//! An insert in a map or a set gives a new header back, and the lowering writes it to the name.
//! It did so for a name with a written type only: behind `let mut m = mk()` each insert was lost
//! with no message. A `push` changes the array in place and was never lost: its forms are controls.
//!
//! A form of `assert_twins` runs two times, with the type in `{: T}` and without it, and both
//! programs must give the same number. The forms of `assert_form` and those that are refused run
//! once, without the type: with it several of them are refused (E2300).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_insert_untyped_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::insert_forms::{DECLS, Form, assert_form, assert_twins, program};
use common::legs::check;
use common::project_parity::{
    Modules, Outcome, assert_refused, build_outcome, can_build, eval_outcome,
};

/// A struct of the program with its own `insert`, `push` and `add`: each one changes the record
/// and gives a status back.
const OWN: &str = "struct Own { n: i64 }
fn mkown() -> Own { return Own { n: 0 } }
fn own_insert(o: Own, k: i64, v: i64) -> i64 { o.n = o.n + k * v  return 0 }
fn own_push(o: Own, k: i64) -> i64 { o.n = o.n + k  return 0 }
fn own_add(o: Own, k: i64) -> i64 { o.n = o.n + k  return 0 }
";
const LIB: Modules = &[(
    "lib_a",
    "pub fn mk() -> map<i64, i64> { let m: map<i64, i64> = {}  return m }\n\
     pub fn ar() -> array<i64> { let a: array<i64> = []  return a }",
)];

const RESULTS: &[Form] = &[
    (
        "map",
        "let mut m{: map<i64, i64>} = mk()\n m.insert(1, 10)\n m.insert(2, 20)\n return m.length * 100 + m.get(2)",
        220,
    ),
    (
        "map_string",
        "let mut m{: map<string, i64>} = mks()\n m.insert(\"a\", 10)\n m.insert(\"b\", 20)\n return m.length * 100 + m.get(\"b\")",
        220,
    ),
    (
        "set",
        "let mut s{: set<i64>} = st()\n s.add(4)\n s.insert(5)\n return s.length * 10 + s.contains(5)",
        21,
    ),
    (
        "set_string",
        "let mut s{: set<string>} = sts()\n s.add(\"x\")\n s.add(\"y\")\n return s.length * 10 + s.contains(\"y\")",
        21,
    ),
    // More elements than the first capacity.
    (
        "array",
        "let mut a{: array<i64>} = ar()\n a.push(1)\n a.push(2)\n a.push(3)\n a.push(4)\n a.push(5)\n a.push(6)\n return a.length * 10 + a[5]",
        66,
    ),
];

const PLACES: &[Form] = &[
    (
        "while",
        "let mut m{: map<i64, i64>} = mk()\n let mut i: i64 = 0\n while i < 5 { m.insert(i, i)\n i = i + 1 }\n return m.length * 100 + m.get(4)",
        504,
    ),
    (
        "for",
        "let mut m{: map<i64, i64>} = mk()\n for i in 0..6 { m.insert(i, i + 2) }\n return m.length * 100 + m.get(5)",
        607,
    ),
    (
        "for_each",
        "let src: array<i64> = [4, 5, 6]\n let mut s{: set<i64>} = st()\n for x in src { s.add(x) }\n return s.length",
        3,
    ),
    (
        "if",
        "let c: i64 = 1\n let mut m{: map<i64, i64>} = mk()\n if c > 0 { m.insert(1, 7) } else { m.insert(1, 8) }\n return m.length * 100 + m.get(1)",
        107,
    ),
    (
        "arm",
        "let c: i64 = 1\n let mut m{: map<i64, i64>} = mk()\n match c { 1 => { m.insert(1, 7) } _ => { m.insert(1, 8) } }\n return m.length * 100 + m.get(1)",
        107,
    ),
    (
        "inner_let",
        "let c: i64 = 1\n let mut r: i64 = 0\n if c > 0 { let mut m{: map<i64, i64>} = mk()\n m.insert(1, 5)\n r = m.length * 100 + m.get(1) }\n return r",
        105,
    ),
];

/// The other values with a declared type. Behind `let mut b = a` the map `a` keeps its length, and
/// the arrays `a` and `b` are one, with and without the type.
const VALUES: &[Form] = &[
    (
        "alias_map",
        "let mut a: map<i64, i64> = {}\n a.insert(1, 1)\n let mut b{: map<i64, i64>} = a\n b.insert(2, 2)\n return b.length * 100 + a.length",
        202,
    ),
    (
        "alias_array",
        "let mut a: array<i64> = [1]\n let mut b{: array<i64>} = a\n b.push(2)\n return b.length * 100 + a.length",
        202,
    ),
    (
        "alias_of_alias",
        "let mut a{: map<i64, i64>} = mk()\n let mut b{: map<i64, i64>} = a\n b.insert(1, 7)\n return b.length * 100 + b.get(1)",
        107,
    ),
    (
        "field",
        "let o{: Bag} = bag()\n let mut m{: map<i64, i64>} = o.ids\n m.insert(1, 7)\n return m.length * 100 + m.get(1)",
        107,
    ),
    (
        "field_of_field",
        "let o: Out = Out { b: bag(), n: 1 }\n let mut a{: array<i64>} = o.b.xs\n a.push(7)\n return a.length * 100 + a[0]",
        107,
    ),
    (
        "tuple",
        "let (a, b) = (mk(), 0)\n a.insert(1, 7)\n return a.length * 100 + a.get(1) + b",
        107,
    ),
    (
        "in_field_of_call",
        "let mut o{: Bag} = bag()\n o.ids.insert(1, 7)\n o.tags.add(3)\n return o.ids.length * 100 + o.ids.get(1) + o.tags.length",
        108,
    ),
    (
        "in_field_of_literal",
        "let mut o{: Bag} = Bag { ids: mk(), xs: ar(), tags: st() }\n o.xs.push(7)\n return o.xs.length * 100 + o.xs[0]",
        107,
    ),
];

#[test]
fn an_update_of_the_result_of_a_call_is_kept() {
    assert_twins(DECLS, &[], RESULTS);
}

#[test]
fn an_update_is_kept_in_every_body() {
    assert_twins(DECLS, &[], PLACES);
}

#[test]
fn an_update_is_kept_for_each_value_with_a_declared_type() {
    assert_twins(DECLS, &[], VALUES);
}

/// `map_new()` gives a `Map` of std. A `Map` of the program with a `map_insert` of its own is a
/// struct: the status of the call is no new value of the name.
#[test]
fn an_insert_in_a_map_of_std_is_kept_and_not_in_one_of_the_program() {
    let std =
        "let mut m{: Map} = map_new()\n m.insert(1, 7)\n return map_len(m) * 100 + map_get(m, 1)";
    assert_twins("", &[], &[("std_map", std, 107)]);
    let own = "struct Map { n: i64 }\nfn map_neu() -> Map { return Map { n: 0 } }\n\
         fn map_insert(v: Map, k: i64, x: i64) -> i64 { v.n = v.n + k * x  return 0 }\n";
    let form = "let o{: Map} = map_neu()\n o.insert(2, 7)\n return o.n * 1";
    assert_twins(own, &[], &[("own_map", form, 14)]);
}

/// The module that calls declares no collection of its own.
#[test]
fn an_update_of_the_result_of_an_imported_function_is_kept() {
    let forms = &[(
        "imported_map",
        "let mut m{: map<i64, i64>} = lib_a.mk()\n m.insert(1, 7)\n return m.length * 100 + m.get(1)",
        107,
    )];
    assert_twins("import lib_a\n", LIB, forms);
}

/// `check`, `mindc test` and the build agree: no engine ends with another number.
#[test]
fn every_engine_gives_the_number_or_refuses_the_program() {
    let control = program(DECLS, RESULTS[0].1, RESULTS[0].2 + 1, false);
    if can_build() {
        let wrong = build_outcome("map_insert_control", &control, &[]);
        assert!(matches!(wrong, Outcome::Score(0)), "a wrong number is seen");
    }
    for (name, body, want) in RESULTS {
        for typed in [true, false] {
            let stem = format!("map_insert_engines_{name}_{typed}");
            let main = program(DECLS, body, *want, typed);
            let source = format!("{main}fn main() -> i64 {{\n    return score()\n}}\n");
            let (status, log) = check("map_insert_check", &stem, &source);
            assert_eq!(status, 0, "{stem}: check\n{log}");
            match eval_outcome(&stem, &main, &[]) {
                Outcome::Score(1) | Outcome::Refused(_) => {}
                Outcome::Score(score) => panic!("{stem}: mindc test gives score {score}"),
                Outcome::Crash(log) => panic!("{stem}: mindc test\n{log}"),
            }
        }
    }
}

/// `push` of the program on a struct of the program is a call: its status is no new value of the
/// name, also when the struct and the function have the names of std.
#[test]
fn a_method_of_a_struct_of_the_program_stays_a_call() {
    let forms: &[Form] = &[(
        "own_result",
        "let o{: Own} = mkown()\n o.insert(2, 3)\n o.push(4)\n o.add(4)\n return o.n",
        14,
    )];
    assert_twins(OWN, &[], forms);
    let vec = "struct Vec { n: i64 }\nfn vec_new() -> Vec { return Vec { n: 0 } }\n\
         fn vec_push(v: Vec, x: i64) -> i64 { v.n = v.n + x  return 0 }\n";
    let form = "let v{: Vec} = vec_new()\n v.push(6)\n v.push(8)\n return v.n";
    assert_twins(vec, &[], &[("own_vec", form, 14)]);
    // The name of an outer map is a struct inside the branch.
    let shadow = "let c: i64 = 1\n let mut m{: map<i64, i64>} = mk()\n let mut n: i64 = 0\n \
         if c > 0 { let m{: Own} = mkown()\n m.insert(2, 7)\n n = m.n }\n m.insert(1, 1)\n \
         return m.length * 100 + n";
    assert_twins(&format!("{DECLS}{OWN}"), &[], &[("shadow", shadow, 114)]);
}

/// A statement of a block whose own value is read.
#[test]
fn an_update_in_a_value_block_is_kept() {
    for (name, value) in [
        ("block", "{ m.insert(1, 7)\n 5 }"),
        ("if", "if c > 0 { m.insert(1, 7)\n 5 } else { 6 }"),
    ] {
        let body = format!(
            "let c: i64 = 1\n let mut m = mk()\n let r: i64 = {value}\n return m.length * 100 + r"
        );
        assert_form(DECLS, &format!("value_{name}"), &body, 105);
    }
}

/// Nothing reads these inserts, so 0.10.6 gave the right number: each program still builds.
#[test]
fn an_update_that_nothing_reads_stops_no_program() {
    for (name, body, want) in [
        (
            "region",
            "let mut m = mk()\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 5 }\n return r",
            5,
        ),
        (
            "operand",
            "let mut m = mk()\n return { m.insert(1, 7)\n 5 } + 2",
            7,
        ),
        (
            "condition",
            "let mut m = mk()\n let mut i: i64 = 0\n while { m.insert(i, 7)\n i } < 4 { i = i + 1 }\n return i",
            4,
        ),
        (
            "break",
            "let mut m = mk()\n let mut i: i64 = 0\n while i < 9 { if i == 2 { m.insert(i, 1)\n break }\n m.insert(i, 2)\n i = i + 1 }\n return i",
            2,
        ),
        (
            "element",
            "let g: array<map<i64, i64>> = [mk()]\n let mut n: i64 = 0\n for m in g { m.insert(1, 7)\n n = n + 1 }\n return n",
            1,
        ),
    ] {
        assert_form(DECLS, &format!("unread_{name}"), body, want);
    }
}

/// These places lost the insert with a written type too.
#[test]
fn an_update_of_an_inner_place_or_in_a_module_is_kept() {
    let two = "let mut o{: Out} = Out { b: bag(), n: 1 }\n o.b.ids.insert(1, 7)\n \
         return o.b.ids.length * 100 + o.b.ids.get(1)";
    assert_twins(DECLS, &[], &[("two_steps", two, 107)]);
    let many = format!("{DECLS}struct Many {{ ms: array<map<i64, i64>> }}\n");
    let element = "let mut o{: Many} = Many { ms: [mk()] }\n o.ms[0].insert(1, 7)\n \
         return o.ms[0].length * 100 + o.ms[0].get(1)";
    assert_twins(&many, &[], &[("field_element", element, 107)]);
    let inner = "module q { pub fn inner() -> i64 { let mut m = mk()\n m.insert(1, 7)\n \
         return m.length * 100 + m.get(1) } }\n";
    let decls = format!("{DECLS}{inner}");
    assert_twins(&decls, &[], &[("module", "return inner()", 107)]);
}

/// A call whose value the program reads was right before, and it stays as it is.
#[test]
fn an_update_whose_value_is_read_stays_a_value() {
    for (name, extra, body, want) in [
        (
            "let",
            "",
            "let a = mk()\n let b: map<i64, i64> = a.insert(1, 7)\n return b.length * 100 + b.get(1)",
            107,
        ),
        (
            "same_name",
            "",
            "let mut a = mk()\n a = a.insert(1, 7)\n return a.length * 100 + a.get(1)",
            107,
        ),
        (
            "argument",
            "fn read(m: map<i64, i64>) -> i64 { return m.length * 100 + m.get(1) }\n",
            "let a = mk()\n return read(a.insert(1, 7))",
            107,
        ),
        (
            "return",
            "fn give() -> map<i64, i64> { let a = mk()\n return a.insert(1, 7) }\n",
            "let m: map<i64, i64> = give()\n return m.length * 100 + m.get(1)",
            107,
        ),
        (
            "if",
            "",
            "let c: i64 = 1\n let a = mk()\n let b: map<i64, i64> = if c > 0 { a.insert(1, 7) } else { a }\n return b.length * 100 + b.get(1)",
            107,
        ),
        (
            "match",
            "",
            "let c: i64 = 1\n let a = mk()\n let b: map<i64, i64> = match c { 1 => a.insert(1, 7), _ => a }\n return b.length * 100 + b.get(1)",
            107,
        ),
        (
            "block",
            "",
            "let a = mk()\n let b: map<i64, i64> = { let k: i64 = 1\n a.insert(k, 7) }\n return b.length * 100 + b.get(1)",
            107,
        ),
        (
            "tail_after_update",
            "fn give() -> map<i64, i64> { let mut a = mk()\n a.insert(1, 7)\n a.insert(2, 8) }\n",
            "let m: map<i64, i64> = give()\n return m.length * 100 + m.get(1)",
            207,
        ),
    ] {
        assert_form(
            &format!("{DECLS}{extra}"),
            &format!("read_{name}"),
            body,
            want,
        );
    }
}

/// The type of the receiver is not known to the lowering: the program is refused by name.
#[test]
fn a_receiver_of_unknown_type_is_refused_by_name() {
    for (name, value, code) in [
        ("if", "if c > 0 { mk() } else { mk() }", "E6009"),
        ("match", "match c { 1 => mk(), _ => mk() }", "E6009"),
        ("block", "{ mk() }", "E1001"),
    ] {
        let body = format!(
            "let c: i64 = 1\n let mut m = {value}\n m.insert(1, 7)\n return m.length * 100 + m.get(1)"
        );
        let main = program(DECLS, &body, 107, false);
        assert_refused(&format!("map_insert_unknown_{name}"), &main, &[], &[code]);
    }
}
