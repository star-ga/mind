// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The place of a store runs one time, from left to right, before the value: `a[f()] += v`
//! calls `f` once, and the store goes to the element that was read. The MLIR executable and
//! `mindc test` give the same.
//!
//! Each call `t(c, d)` gives `d` and writes the digit `d` in a trace, `c.n`.
//!
//! Mutants that turn it red: `is_plain` true for a call, for a block, or for every index
//! (`parser/compound.rs`); `take(1)` for `take(last + 1)` in `name_parts` (`part_before_*`);
//! `parts` without its arm for a field or for an element (the places of two and three levels);
//! no record of the array in `Order::lift` (`receiver_index_first` and
//! `value_gives_the_name_of_the_record_to_another`); the span of the part for the read of its
//! name (`a_part_from_a_module_runs_once`); a name that a program can write for `PLACE_PART`
//! (`a_written_name_keeps_its_value`); no `is_part_name` in `stored_name`
//! (`a_store_in_the_array_of_a_call_is_seen_or_refused`); the value before the index in
//! `eval_index_assign_threaded` or in `assign_field_element` (the plain stores).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_store_place_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "compound_store_place_run/late.rs"]
mod late;
#[path = "compound_store_place_run/order.rs"]
mod order;
#[path = "compound_store_place_run/plain.rs"]
mod plain;

use common::project_parity::{assert_both, assert_build, check};

const PRELUDE: &str = "struct C { n: i64 }
struct P { x: i64, y: i64 }
struct Q { xs: [i64; 3], k: i64 }
struct V { xs: array<i64>, k: i64 }
struct W { p: P, q: Q, v: V }
fn t(c: C, d: i64) -> i64 { let mut m = c; m.n = m.n * 10 + d; return d; }
fn tp(c: C, p: P) -> P { t(c, 1); return p; }
fn tq(c: C, q: Q) -> Q { t(c, 1); return q; }
fn tv(c: C, v: V) -> V { t(c, 1); return v; }
fn tw(c: C, w: W) -> W { t(c, 1); return w; }
fn bump(c: C) -> i64 { let mut m = c; m.n = m.n + 1; return 5; }
fn next(c: C) -> i64 { bump(c); return c.n; }
fn new_w() -> W {
    return W { p: P { x: 1, y: 2 }, q: Q { xs: [1, 2, 3], k: 0 }, v: V { xs: [1, 2, 3], k: 0 } };
}
fn in_slice(c: C, s: &mut [i64]) -> i64 { s[t(c, 1)] += 5; return 0; }
fn of_v(n: i64, v: V) -> array<i64> { return v.xs; }
fn of_q(c: C, q: Q) -> [i64; 3] { t(c, 1); return q.xs; }
fn up_q(q: Q) -> i64 { let mut m = q; m.xs[1] = 9; return 5; }
fn up_v(v: V) -> i64 { let mut m = v; let n: array<i64> = [7, 7, 7]; m.xs = n; return 5; }
";
const FIX: &str = "let mut a: [i64; 3] = [1, 10, 100];";
const DYN: &str = "let mut a: array<i64> = [1, 10, 100];";
const PS: &str = "[P { x: 1, y: 2 }, P { x: 3, y: 4 }]";
const VS: &str = "[V { xs: [1, 2], k: 0 }, V { xs: [10, 20], k: 0 }]";

/// One program with a function for each row (its name, its body, its value). `score()` is the
/// number of the first row with another value, 0 when each row is right.
fn rows(stem: &str, rows: &[(&str, String, i64)]) {
    let mut main = PRELUDE.to_string();
    let mut score = String::from("fn score() -> i64 {\n");
    for (at, (name, body, want)) in rows.iter().enumerate() {
        main += &format!("fn {name}() -> i64 {{ let c = C {{ n: 0 }}; {body} }}\n");
        score += &format!("    if {name}() != {want} {{ return {}; }}\n", at + 1);
    }
    assert!(!rows.is_empty() && rows.len() < 100, "{stem}: rows");
    assert_both(stem, &format!("{main}{score}    return 0;\n}}"), &[], 0);
}

fn row(name: &'static str, body: impl Into<String>, want: i64) -> (&'static str, String, i64) {
    (name, body.into(), want)
}

#[test]
fn each_operator_runs_the_index_of_an_array_once() {
    let ops = [
        ("add", "+=", 13),
        ("sub", "-=", 7),
        ("mul", "*=", 30),
        ("div", "/=", 3),
        ("rem", "%=", 1),
        ("and", "&=", 2),
        ("or", "|=", 11),
        ("xor", "^=", 9),
        ("shl", "<<=", 80),
        ("shr", ">>=", 1),
    ];
    for (kind, array) in [("fixed", FIX), ("dynamic", DYN)] {
        let all: Vec<_> = ops
            .iter()
            .map(|(name, op, want)| {
                let body = format!("{array} a[t(c, 1)] {op} 3; return c.n * 1000 + a[1];");
                (*name, body, 1000 + want)
            })
            .map(|(name, body, want)| (["op_", name].concat(), body, want))
            .collect();
        let all: Vec<_> = all
            .iter()
            .map(|(n, b, w)| (n.as_str(), b.clone(), *w))
            .collect();
        rows(&format!("operators_{kind}"), &all);
    }
}

#[test]
fn a_store_goes_to_the_element_that_was_read() {
    let all = "return c.n * 1000000 + a[0] * 10000 + a[1] * 100 + a[2];";
    rows(
        "counter",
        &[
            row("fixed", format!("{FIX} a[next(c)] += 5; {all}"), 1011600),
            row("dynamic", format!("{DYN} a[next(c)] += 5; {all}"), 1011600),
            row("memory", format!("{DYN} a[c.n] += bump(c); {all}"), 1061100),
        ],
    );
}

#[test]
fn each_kind_of_place_runs_once() {
    let ret = |place: &str| format!("return c.n * 1000 + {place};");
    let place = |name, init: String, stmt: &str, read: &str, want| {
        row(name, format!("{init} {stmt} {}", ret(read)), want)
    };
    let p = || "let p = P { x: 1, y: 2 };".to_string();
    let w = || "let w = new_w();".to_string();
    let (ps, vs) = (
        || format!("let mut a: array<P> = {PS};"),
        || format!("let mut a: array<V> = {VS};"),
    );
    rows(
        "places",
        &[
            place("value", FIX.into(), "a[t(c, 1)] += t(c, 2);", "a[1]", 12012),
            place(
                "narrow",
                "let mut a: [u8; 3] = [1, 200, 100];".into(),
                "a[t(c, 1)] += 100;",
                "(a[1] as i64)",
                1044,
            ),
            place(
                "float",
                "let mut a: [f64; 3] = [1.0, 2.5, 3.0];".into(),
                "a[t(c, 1)] *= 2.0;",
                "(a[1] as i64)",
                1005,
            ),
            place(
                "unsigned",
                "let mut a: array<u64> = [1, 18446744073709551615, 3];".into(),
                "a[t(c, 1)] /= 2;",
                "((a[1] >> 60) as i64)",
                1007,
            ),
            place("slice", DYN.into(), "in_slice(c, &mut a);", "a[1]", 1015),
            place("field", p(), "tp(c, p).x += t(c, 2);", "p.x", 12003),
            place(
                "two_fields",
                w(),
                "tw(c, w).p.x += t(c, 2);",
                "w.p.x",
                12003,
            ),
            place("element_field", ps(), "a[t(c, 1)].x += 5;", "a[1].x", 1008),
            place(
                "fixed_element_field",
                format!("let mut a: [P; 2] = {PS};"),
                "a[t(c, 1)].x += 5;",
                "a[1].x",
                1008,
            ),
            place(
                "field_element",
                "let q = Q { xs: [1, 2, 3], k: 0 };".into(),
                "tq(c, q).xs[t(c, 2)] += t(c, 3);",
                "q.xs[2]",
                123006,
            ),
            place(
                "field_dynamic_element",
                "let v = V { xs: [1, 2, 3], k: 0 };".into(),
                "tv(c, v).xs[t(c, 2)] += t(c, 3);",
                "v.xs[2]",
                123006,
            ),
            place(
                "three_levels",
                w(),
                "tw(c, w).q.xs[t(c, 2)] += t(c, 3);",
                "w.q.xs[2]",
                123006,
            ),
            place(
                "element_field_element",
                vs(),
                "a[t(c, 1)].xs[t(c, 0)] += t(c, 3);",
                "a[1].xs[0]",
                103013,
            ),
            place(
                "index_of_an_index",
                format!("{FIX} let b: [i64; 3] = [2, 1, 0];"),
                "a[b[t(c, 1)]] += t(c, 2);",
                "a[1]",
                12012,
            ),
        ],
    );
}

/// A part that is written with its module is the call or the constant of that module, by the
/// name of the module and by an alias. Each row counts the calls.
#[test]
fn a_part_from_a_module_runs_once() {
    let places = "struct C { n: i64 }
struct P { x: i64, y: i64 }
pub const K: i64 = 1;
pub fn f(c: C, d: i64) -> i64 { let mut m = c; m.n = m.n * 10 + d; return d; }
pub fn mk(c: C, p: P) -> P { f(c, 1); return p; }
export { C, P, K, f, mk };
";
    for (stem, import, name) in [
        ("module", "import places;", "places"),
        ("module_alias", "import places as pl;", "pl"),
    ] {
        let main = format!(
            "{import}
fn dot() -> i64 {{ let c = C {{ n: 0 }}; {FIX} a[{name}.f(c, 1)] += 5; return c.n * 1000 + a[1]; }}
fn path() -> i64 {{ let c = C {{ n: 0 }}; {DYN} a[{name}::f(c, 1)] += 5; return c.n * 1000 + a[1]; }}
fn constant() -> i64 {{ let c = C {{ n: 0 }}; {DYN} a[{name}.K + {name}.f(c, 1)] += 5; \
             return c.n * 1000 + a[2]; }}
fn record() -> i64 {{ let c = C {{ n: 0 }}; let p = P {{ x: 1, y: 2 }}; {name}.mk(c, p).x += 5; \
             return c.n * 1000 + p.x; }}
fn score() -> i64 {{
    if dot() != 1015 {{ return 1; }}
    if path() != 1015 {{ return 2; }}
    if constant() != 1105 {{ return 3; }}
    if record() != 1006 {{ return 4; }}
    return 0;
}}"
        );
        // `mindc test` refuses the alias of an import by name.
        if name == "pl" {
            assert_build(stem, &main, &[("places", places)], 0);
        } else {
            assert_both(stem, &main, &[("places", places)], 0);
        }
    }
}

/// `mindc test` does not run a method of a trait, so this place has the executable only.
#[test]
fn a_method_in_a_place_runs_once() {
    let main = format!(
        "{PRELUDE}trait Me {{ fn me(self, c: C) -> P }}
impl Me for P {{ fn me(self, c: C) -> P {{ t(c, 1); return self; }} }}
fn score() -> i64 {{ let c = C {{ n: 0 }}; let p = P {{ x: 1, y: 2 }}; p.me(c).x += t(c, 2); \
         return c.n * 10 + p.x; }}"
    );
    assert_build("method", &main, &[], 123);
}

/// The warning names the variable that the program writes at the start of the place, and a place
/// that starts with a call has none. A warning fails no test of a project.
// Mutants: `By::Part` as a `let`; no `severity_of` in `module_lets::of_entry`.
#[test]
fn a_warning_names_the_variable_of_the_program() {
    let one = [("one", "pub fn at() -> i64 { return 1; }\n")];
    let list = "struct V { xs: array<i64> }\nfn give(v: V) -> V { return v; }\n";
    let score = |body: &str| format!("import one;\n{list}fn score() -> i64 {{ {body} }}\n");
    let start = "let v = V { xs: [1, 2] };";
    for (stem, body, warns) in [
        (
            "named_field",
            format!("{start} v.xs[one.at()] += 5; return v.xs[1];"),
            true,
        ),
        (
            "named_plain",
            format!("{start} v.xs[one.at()] = 7; return v.xs[1];"),
            true,
        ),
        (
            "named_call",
            format!("{start} give(v).xs[one.at()] += 5; return v.xs[1];"),
            false,
        ),
        (
            "named_mut",
            format!(
                "let mut {} v.xs[one.at()] += 5; return v.xs[1];",
                &start[4..]
            ),
            false,
        ),
    ] {
        let main = score(&body);
        assert_both(stem, &main, &one, 7);
        let (status, log) = check(stem, &main, &one);
        assert_eq!(status, 0, "{stem}\n{log}");
        assert!(
            !log.contains("__mind"),
            "{stem}: a name of the compiler\n{log}"
        );
        assert_eq!(log.contains("a part of `v`"), warns, "{stem}\n{log}");
        assert_eq!(log.contains("not_mutable"), warns, "{stem}\n{log}");
    }
}
