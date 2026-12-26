// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `{ a }`, one expression in braces without a comma, is a block and gives `a`. It is a set of
//! one element where the place is written as a set, and refused where the file does not tell.
//!
//! It was a set at each place: `let n: i64 = { 5 }; return n;` returned an address.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test one_in_braces_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

use libmind::ast::Node;
use libmind::parser::parse_with_diagnostics;

const T: &str = "one_in_braces_run";

const ITEMS: &str = "struct P { x: i64, y: i64 }
struct Bag { s: set<i64>, n: i64 }
type Numbers = set<i64>;
enum E { S(set<i64>), N(i64) }
fn inc(v: i64) -> i64 { return v + 1; }
fn id<A>(v: A) -> A { return v; }
fn has(s: set<i64>) -> i64 { if s.contains(5) { return 7; } return 0; }
fn block() -> i64 { { 5 } }
fn back() -> i64 { return { 5 }; }
fn five() -> set<i64> { { 5 } }
fn five_back() -> set<i64> { return { 5 }; }
fn give(z: i64) -> set<i64> { let s = { 5 }; if z > 1 { s } else { s } }
fn arm(c: i64) -> set<i64> {
    let s = { 5 };
    let q: set<i64> = { 1, 2 };
    match c { 0 => s, _ => q }
}
fn opt(z: i64) -> Option<set<i64>> {
    let s = if z > 1 { { 5 } } else { { 6 } };
    return Some(s);
}
fn pair(z: i64) -> (set<i64>, i64) {
    let s = { 5 };
    if z > 1 { (s, 1) } else { (five(), 2) }
}
fn branch(z: i64) -> i64 { if z > 1 { { 5 } } else { { 6 } } }
fn text() -> string { { \"abc\" } }
fn hand() -> Option<i64> { let o = Some({ 5 }); let v = o?; return Some(has(v)); }
";

/// Constants without a type. `mindc test` has no set literal, so its rows stand without them.
const CONSTANTS: &str = "fn before() -> i64 { return has(FIVE); }
const FIVE = { 5 };
const AGAIN = FIVE;
";

/// The place is no set: the braces give the expression.
const BLOCKS: &[(&str, i32)] = &[
    ("let a: i64 = { 5 }; return a;", 5),
    ("let a = { 5 }; return a;", 5),
    ("let a = { 5 }; let b = a; return inc(b);", 6),
    (
        "let z = 3; let a = { if z > 1 { 5 } else { 6 } }; return a;",
        5,
    ),
    (
        "let z = 3; let a = { match z { 3 => 5, _ => 6 } }; return a;",
        5,
    ),
    ("let k = 3; let a = { k }; return a;", 3),
    ("let a = { { 5 } }; return a;", 5),
    ("let a: i64 = { let b: i64 = 4; { b + 1 } }; return a;", 5),
    ("return { 5 } + 1;", 6),
    ("return 1 + { 5 };", 6),
    ("return inc({ 5 });", 6),
    ("return block() + back() + branch(1);", 16),
    ("let p = P { x: { 5 }, y: 1 }; return p.x;", 5),
    ("let b = Bag { s: { 5 }, n: { 4 } }; return b.n;", 4),
    ("let p = P { x: 1, y: 1 }; p.y = { 5 }; return p.y;", 5),
    ("let mut a: i64 = 1; a = { 5 }; return a;", 5),
    ("let mut a = 1; a = { 5 }; return a;", 5),
    ("let xs: [i64; 2] = [1, { 5 }]; return xs[1];", 5),
    ("let xs: [i64; 3] = [1, 5, 7]; return xs[{ 1 }];", 5),
    ("let xs: array<i64> = [1]; xs.push({ 5 }); return xs[1];", 5),
    ("let (m, n) = (1, { 5 }); return m + n;", 6),
    ("let t = (1, { 5 }); return t.0 + inc(t.1);", 7),
    (
        "let z = 3; let a = if z > 1 { { 5 } } else { { 6 } }; return inc(a);",
        6,
    ),
    ("let k = 1; if { k } == 1 { return 5; } return 6;", 5),
    ("let n = { 5 }; return match n { x => inc(x) };", 6),
    ("let n = { 5 }; let mut m = 3; m = n; return inc(m);", 6),
    // The arm has a name of its own.
    (
        "let v = { 5 }; let k = match opt(2) { Some(v) => has(v), None => 0 }; return v + k;",
        12,
    ),
    (
        "let e = E::N({ 5 }); return match e { E::N(v) => v, E::S(s) => 9 };",
        5,
    ),
    (
        "let o = Some({ 5 }); return match o { Some(v) => v, None => 9 };",
        5,
    ),
    ("let t = text(); return t.len();", 3),
    (
        "let mut i = 0; while i < 5 { { i = inc(i); } { inc(i) } } return i;",
        5,
    ),
    // A call that changes its array, alone in braces, is that statement.
    (
        "let mut v: array<i64> = [1]; for i in 0..20 { { v.push(i) } } return v.len();",
        21,
    ),
    (
        "let mut v: array<i64> = [1]; for i in 7..9 { if i > 7 { { v.push(i) } } } return v[1];",
        8,
    ),
];

/// The place is written as a set, or the name is used as one.
const SETS: &[(&str, i32)] = &[
    ("let s: set<i64> = { 5 }; return has(s);", 7),
    ("return has({ 5 });", 7),
    ("return has(five()) + has(five_back());", 14),
    ("let b = Bag { s: { 5 }, n: 1 }; return has(b.s);", 7),
    ("let mut s: set<i64> = {}; s = { 5 }; return has(s);", 7),
    ("let s = { 5 }; return has(s);", 7),
    ("let s = { 5, }; return has(s);", 7),
    // Another name takes the value: its uses count too.
    ("let s = { 5 }; let t = s; return has(t);", 7),
    (
        "let s = { 5 }; let t = s; let u = t; return has(u) + has(s);",
        14,
    ),
    (
        "let s = { 5 }; let t = if inc(1) > 1 { s } else { s }; return has(t);",
        7,
    ),
    (
        "let s = { 5 }; if inc(1) > 1 { let t = s; return has(t); } return 0;",
        7,
    ),
    (
        "let s = { 5 }; return has(if inc(1) > 1 { s } else { s });",
        7,
    ),
    ("let s = { 5 }; let t = (s, 1); return has(t.0);", 7),
    (
        "let s = { 5 }; let t = (s, 1); let u = t; return has(u.0);",
        7,
    ),
    ("let s = { 5 }; let (a, b) = (s, 1); return has(a) + b;", 8),
    // The braces stand in a tuple: the name of the part tells what they are.
    ("let (s, n) = ({ 5 }, 1); return has(s) + n;", 8),
    ("let (n, s) = ((1), ({ 5 })); return has(s) + n;", 8),
    // So does the name of an `if` or a `match` that ends in them.
    (
        "let s = if inc(1) > 1 { { 5 } } else { { 6 } }; return has(s);",
        7,
    ),
    (
        "let s = match inc(1) { 1 => { { 6, } }, _ => { let k = 5; { k } } }; return has(s);",
        7,
    ),
    ("return has(arm(0));", 7),
    // An arm, a closure, a payload, a later name and the end of a branch take the value.
    ("let s = { 5 }; return match s { x => has(x) + 2 };", 9),
    (
        "let s = { 5 }; let f = |s; n: i64| -> i64 { return has(s) + n; }; return f(2);",
        9,
    ),
    (
        "return match opt(2) { Some(s) => has(s) + 2, None => 0 };",
        9,
    ),
    (
        "let s = { 5 }; let mut t = five(); t = s; return has(t) + 2;",
        9,
    ),
    (
        "let s = if inc(1) > 1 { { 5 } } else { { 6 } }; let mut t = five(); t = s; \
         return has(t) + 2;",
        9,
    ),
    (
        "let r = if inc(1) > 1 { let s = { 5 }; s } else { five() }; return has(r) + 2;",
        9,
    ),
    ("let (s, n) = pair(2); return has(s) + n;", 8),
    // An inner function has names of its own.
    (
        "let s = { 5 }; fn other(s: i64) -> i64 { return inc(s); } return has(s) + other(1);",
        9,
    ),
    // The variable of the loop is another `s`.
    (
        "let s = { 5 }; let mut n = 0; for s in 0..3 { n = n + inc(s); } return has(s) + n;",
        13,
    ),
    // A number has no method of a set.
    ("let s = { 5 }; let t = s; return t.len();", 1),
    ("let s = { 5 }; if s.contains(5) { return 1; } return 0;", 1),
    ("return has(give(3));", 7),
    // The payload of `Some` has no written type: the arm and `?` tell what it is.
    (
        "let o = Some({ 5 }); return match o { Some(v) => has(v) + 2, None => 9 };",
        9,
    ),
    ("return match hand() { Some(v) => v + 2, None => 0 };", 9),
    // A constant without a type is what the functions of the file take it as.
    ("return has(FIVE) + 2;", 9),
    ("return has(AGAIN) + before();", 14),
    // The branch has an `s` of its own.
    (
        "let s: i64 = 1; let mut r = if s > 0 { let s = { 5 }; s } else { five() }; r = { 5 }; \
         return has(r) + s;",
        8,
    ),
    (
        "let k = 1; let f = |k; x: set<i64>| -> i64 { return has(x) + k; }; let s = { 5 }; \
         return f(s);",
        8,
    ),
    ("let s = { 5 }; let mut t = { 6 }; t = s; return has(t);", 7),
    ("let s = { 5 }; let t = s as set<i64>; return has(t);", 7),
    ("let t = { 5 } as set<i64>; return has(t);", 7),
    (
        "let e = E::S({ 5 }); return match e { E::S(s) => has(s), E::N(v) => v };",
        7,
    ),
];

/// The file does not tell what the place is.
const REFUSED: &[&str] = &[
    "let s = { 5 }; return s.len() + inc(s);",
    "let s = { text() }; return s.len();",
    "let mut n = 0; for v in { 5 } { n = n + v; } return n;",
    "let s: set<i64> = { 5 }; if s == { 5 } { return 1; } return 0;",
    "return elsewhere({ 5 });",
    "let s = { 5 }; let a = [s]; return has(a[0]);",
    "return elsewhere({ { 5 } });",
    "let s = if inc(1) > 1 { { 5 } } else { { 6, } }; return elsewhere(s);",
    "let (s, n) = if inc(1) > 1 { ({ 5 }, 1) } else { ({ 6, }, 2) }; return has(s) + n;",
    "return match ({ 5 }, 1) { (s, n) => has(s) + n };",
    "return match Some({ 5 }) { Some(v) => has(v), None => 9 };",
    "let o = Some({ 5 }); return has(o.unwrap());",
    "return elsewhere({ if 1 > 0 { 5 } else { 6 } });",
    "return elsewhere({ match 1 { 1 => 5, _ => 6 } });",
    "return elsewhere({ region { 5 } });",
    "let s = { if inc(1) > 1 { 5 } else { 6 } }; return elsewhere(s);",
    "let xs = [{ 5 }]; return has(xs[0]);",
    "let m = {1: { 5 }}; return has(m.get(1));",
    // A record and an enum of another file. This file has a field `n` and a variant `N` too.
    "let s = { 5 }; let b = Other { n: s, k: 1 }; return has(b.n);",
    "let s = { 5 }; return elsewhere(Other::N(s));",
];

/// Constants whose place no function of the file tells: another file can read them.
const REFUSED_CONSTANTS: &[&str] = &["const N = { 5 };", "const N = { 5 };\nconst M = N;"];

/// Braces around statements are a block at each place.
const FORMS: &[&str] = &["return elsewhere({ { let v = 5; v } });"];

/// The number of sets where the build refuses the form at each value: a set through an alias
/// (E2032), a part of a tuple without a written type (E6009), and a generic call with a block, an
/// `if` or a `match` as its argument.
const TREES: &[(&str, usize)] = &[
    ("let s: Numbers = { 5 }; return has(s);", 1),
    ("let t = ({ 5 }, 1); return has(t.0) + t.1;", 1),
    ("return id({ 5 });", 0),
];

fn program(body: &str) -> String {
    format!("{ITEMS}{CONSTANTS}fn main() -> i64 {{\n    {body}\n}}\n")
}

fn gives(table: &[(&str, i32)], kind: &str) {
    let mut wrong = Vec::new();
    for (i, (body, want)) in table.iter().enumerate() {
        match legs::mlir_exit(T, &format!("{kind}_{i}"), &program(body)) {
            Some(status) if status != *want => wrong.push(format!("{body}: {status}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_block_of_one_expression_gives_it() {
    gives(BLOCKS, "block");
}

#[test]
fn a_place_written_as_a_set_takes_a_set_of_one_element() {
    gives(SETS, "set");
}

/// `mindc test` gives the same values. It has no set literal.
#[test]
fn the_evaluator_agrees() {
    let mut tests = String::new();
    let set = |body: &str| sets(body) > 0 || body.contains("opt(");
    let rows = BLOCKS.iter().filter(|(body, _)| !set(body));
    let rows: Vec<_> = rows.collect();
    assert!(rows.len() > 20, "{rows:?}");
    for (i, (body, want)) in rows.iter().enumerate() {
        tests += &format!("fn row{i}() -> i64 {{\n    {body}\n}}\n");
        tests += &format!("#[test]\nfn t{i}() {{ assert row{i}() == {want}; }}\n");
    }
    let (rc, out) = legs::eval_test(T, "evaluator", &format!("{ITEMS}{tests}"));
    assert_eq!(rc, 0, "{out}");
    let passed = format!("{} passed; 0 failed", rows.len());
    assert!(out.contains(&passed), "{out}");
}

/// The number of sets in the tree of `main`.
fn sets(body: &str) -> usize {
    match parse_with_diagnostics(&program(body)) {
        Ok(module) => {
            let is_main = |item: &&Node| matches!(item, Node::FnDef(f, _) if f.name == "main");
            let main = module.items.iter().find(is_main).expect("main");
            format!("{main:?}").matches("SetLit").count()
        }
        Err(found) => panic!("{body}: {}: {}", found[0].code, found[0].message),
    }
}

#[test]
fn the_place_decides_the_tree() {
    for (body, _) in BLOCKS {
        assert_eq!(sets(body), usize::from(body.contains("s: { 5 }")), "{body}");
    }
    for (body, _) in SETS {
        let written = ["{ 5", "{ 6", "{ k }"].iter();
        let written: usize = written.map(|set| body.matches(set).count()).sum();
        assert_eq!(sets(body), written, "{body}");
    }
    for (body, want) in TREES {
        assert_eq!(sets(body), *want, "{body}");
    }
    for body in FORMS {
        assert_eq!(sets(body), 0, "{body}");
    }
}

#[test]
fn a_place_of_unknown_type_is_refused_one_time() {
    for body in REFUSED {
        let Err(found) = parse_with_diagnostics(&program(body)) else {
            panic!("accepted: {body}");
        };
        assert_eq!(found.len(), 1, "{body}: {found:?}");
        assert_eq!(found[0].code, "E1001", "{body}");
        let needle = "a set of one element is `{ a, }`, the value itself is `a`";
        assert!(found[0].message.contains(needle), "{}", found[0].message);
    }
    for items in REFUSED_CONSTANTS {
        let source = format!("{items}\nfn main() -> i64 {{ return 0; }}\n");
        let Err(found) = parse_with_diagnostics(&source) else {
            panic!("accepted: {items}");
        };
        assert_eq!(
            (found.len(), found[0].code),
            (1, "E1001"),
            "{items}: {found:?}"
        );
    }
}

/// `let t = if c { s } else { s };`, line for line, was twice the work at each line.
#[test]
fn a_value_that_goes_through_many_names_is_followed_in_time() {
    let mut lines = "let c = 2; let s = { 5 }; let t0 = s;\n".to_string();
    for i in 1..=40 {
        lines += &format!("let t{i} = if c > 1 {{ t{0} }} else {{ t{0} }};\n", i - 1);
    }
    assert_eq!(sets(&format!("{lines}return has(t40);")), 1);
    let mut pairs = "let s = { 5 }; let t0 = (s, s);\n".to_string();
    for i in 1..=40 {
        pairs += &format!("let t{i} = (t{0}, t{0});\n", i - 1);
    }
    assert!(parse_with_diagnostics(&program(&format!("{pairs}return 0;"))).is_err());
}
