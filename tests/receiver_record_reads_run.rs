// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two wrong values that are refused: a method call whose method takes another record (E2001),
//! in each place of a call and with records of another file, and the read of a function that
//! gives a number and ends with a mutator (E2300), from another file and as a method.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test receiver_record_reads_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{Modules, assert_build, assert_refused};

/// `score()` gets the value of a method call of `of` in the place `body`.
fn placed(of: &str, body: &str) -> String {
    let (value, function) = match of {
        "P" => ("P { a: 7 }", "p_get"),
        _ => ("Q { b: 2 }", "q_get"),
    };
    format!(
        "struct P {{ a: i64 }}\nstruct Q {{ b: i64 }}\nstruct S {{ n: i64 }}\n\
         fn {function}(p: P) -> i64 {{ return p.a }}\n\
         fn score() -> i64 {{\n    let q: {of} = {value}\n{body}\n}}"
    )
}

/// Catches: a walk that leaves out a block of a match arm, a struct literal or an array literal.
#[test]
fn another_record_is_refused_in_each_place() {
    let places = [
        (
            "arm",
            "    match 1 {\n        1 => {\n            let v = q.get()\n            return v\n        }\n        _ => {\n            return 9\n        }\n    }",
        ),
        ("field", "    let s = S { n: q.get() }\n    return s.n"),
        (
            "element",
            "    let xs: [i64; 1] = [q.get()]\n    return xs[0]",
        ),
    ];
    for (name, body) in places {
        assert_refused(name, &placed("Q", body), &[], &["E2001"]);
        assert_build(&format!("right_{name}"), &placed("P", body), &[], 7);
    }
}

const RECORDS: &str = "pub struct P { a: i64 }\npub struct Q { b: i64 }\n";
const TAKES_P: &str = "pub struct P { a: i64 }\npub struct Q { b: i64 }\n\
     pub fn q_get(p: P) -> i64 { return p.a }\n";
const CALL_Q: &str = "fn score() -> i64 {\n    let q: Q = Q { b: 2 }\n    return q.get()\n}";

/// Catches: records and functions of the file alone, and an alias that is not resolved.
#[test]
fn another_record_is_refused_with_records_of_another_file() {
    let local = "struct Q { b: i64 }\nfn q_get(p: P) -> i64 { return p.a }\n";
    let records: Modules = &[("util", RECORDS)];
    for (name, main) in [
        ("bare", format!("use util.P\n{local}{CALL_Q}")),
        (
            "path",
            format!("use util\n{}{CALL_Q}", local.replace("p: P", "p: util.P")),
        ),
        (
            "both",
            format!("use util\nfn q_get(p: P) -> i64 {{ return p.a }}\n{CALL_Q}"),
        ),
    ] {
        assert_refused(name, &main, records, &["E2001"]);
    }
    let main = format!("use util\n{CALL_Q}");
    assert_refused("function", &main, &[("util", TAKES_P)], &["E2001"]);
    let alias = "struct P { a: i64 }\nstruct Q { b: i64 }\ntype R = P\n\
         fn q_get(p: R) -> i64 { return 2 }\n";
    assert_refused("alias", &format!("{alias}{CALL_Q}"), &[], &["E2001"]);
    let right = "pub struct P { a: i64 }\npub struct Q { b: i64 }\n\
         pub fn q_get(q: Q) -> i64 { return q.b }\n";
    assert_build("right_function", &main, &[("util", right)], 2);
}

const GROW: &str = "pub fn grow(m: map<i64, i64>) -> i64 { m.insert(1, 2) }\n";

/// `score()` makes a map `m` and runs `body`.
fn on_map(imports: &str, body: &str) -> String {
    format!(
        "{imports}fn score() -> i64 {{\n    let mut m: map<i64, i64> = map_new()\n    {body}\n}}"
    )
}

/// Catches: the names of another file not carried in the module table.
#[test]
fn a_read_from_another_file_is_refused() {
    let util: Modules = &[("util", GROW)];
    for (name, imports, call) in [
        ("cross_bare", "use util.grow\n", "grow(m)"),
        ("cross_open", "use util\n", "grow(m)"),
        ("cross_path", "use util\n", "util.grow(m)"),
    ] {
        let main = on_map(imports, &format!("let x = {call}\n    return x"));
        assert_refused(name, &main, util, &["E2300"]);
    }
    let chain = format!("{GROW}pub fn outer(m: map<i64, i64>) -> i64 {{ grow(m) }}\n");
    let main = on_map("use util\n", "return outer(m)");
    assert_refused("cross_chain", &main, &[("util", &chain)], &["E2300"]);
    let statement = on_map("use util\n", "grow(m)\n    return 7");
    assert_build("cross_statement", &statement, util, 7);
    let shadowed = on_map(
        "use util\nfn grow(k: map<i64, i64>) -> i64 { return 5 }\n",
        "return grow(m)",
    );
    assert_build("cross_shadowed", &shadowed, util, 5);
}

const T: &str = "struct T { m: map<i64, i64> }\n";
const METHOD: &str = "fn t_grow(t: T) -> i64 { t.m.insert(1, 2) }\n";
const TRAIT: &str = "trait G { fn grow(self) -> i64 }\n\
     impl G for T { fn grow(self) -> i64 { self.m.insert(1, 2) } }\n";
const ON_T: &str = "fn score() -> i64 {\n    let mm: map<i64, i64> = map_new()\n    \
     let t: T = T { m: mm }\n";

/// Catches: a method call that is not taken for the function it reaches.
#[test]
fn a_read_of_a_method_call_is_refused() {
    let read = "    let x = t.grow()\n    return x\n}";
    let drop = "    t.grow()\n    return 7\n}";
    for (name, function) in [("method", METHOD), ("impl", TRAIT)] {
        let main = format!("{T}{function}{ON_T}{read}");
        assert_refused(name, &main, &[], &["E2300"]);
        let main = format!("{T}{function}{ON_T}{drop}");
        assert_build(&format!("{name}_statement"), &main, &[], 7);
    }
    let util = format!("pub {T}pub {METHOD}");
    let main = format!("use util\n{ON_T}{read}");
    assert_refused("method_imported", &main, &[("util", &util)], &["E2300"]);
}

/// `score()` returns `grow()`, a function `-> i64` with the lines `body`.
fn grown(before: &str, body: &str) -> String {
    format!(
        "{before}fn grow() -> i64 {{\n    let mm: map<i64, i64> = map_new()\n    \
         let t: T = T {{ m: mm }}\n    {body}\n}}\nfn score() -> i64 {{ return grow() }}"
    )
}

/// Catches: an import, or a function of one number named `*_insert`, that hides the mutator.
#[test]
fn a_map_with_no_written_type_is_refused_beside_an_import() {
    let other: Modules = &[("util", "pub fn other() -> i64 { return 1 }\n")];
    let import = format!("use util\n{T}");
    for (name, body) in [
        ("field_bound", "let mut m = t.m\n    m.insert(1, 2)"),
        ("field", "t.m.insert(1, 2)"),
        (
            "element",
            "let mut ms: array<map<i64, i64>> = [map_new()]\n    ms[0].insert(1, 2)",
        ),
    ] {
        assert_refused(name, &grown(&import, body), other, &["E2300"]);
    }
    let named = format!("{T}fn q_insert(v: i64) -> i64 {{ return v }}\n");
    let body = "let mut m = t.m\n    m.insert(1, 2)";
    assert_refused("named", &grown(&named, body), &[], &["E2300"]);
}

/// Catches: every method named like a mutator taken for one.
#[test]
fn a_method_of_the_program_keeps_its_value() {
    let record =
        "pub struct B { v: i64 }\npub fn b_insert(b: B, k: i64) -> i64 { return b.v + k }\n";
    let end = "fn f() -> i64 {\n    let b: B = B { v: 3 }\n    b.insert(4)\n}\n\
         fn score() -> i64 { return f() }";
    assert_build("own_local", &format!("{record}{end}"), &[], 7);
    let main = format!("use util\n{end}");
    assert_build("own_imported", &main, &[("util", record)], 7);
}

const PUT: &str = "pub fn put(m: map<i64, i64>) -> i64 { m.insert(1, 5) }\n";
const PASS: &str = "use deep\npub fn pass(m: map<i64, i64>) -> i64 { deep.put(m) }\n";

/// Catches: a mark that stops at the file that the called file imports.
#[test]
fn a_read_over_a_chain_of_files_is_refused() {
    let two: Modules = &[("deep", PUT), ("util", PASS)];
    let read = on_map("use util\n", "let x: i64 = util.pass(m)\n    return x");
    assert_refused("chain", &read, two, &["E2300"]);
    let bare = "use deep.put\npub fn pass(m: map<i64, i64>) -> i64 { put(m) }\n";
    let outer = "use util\npub fn outer(m: map<i64, i64>) -> i64 { util.pass(m) }\n";
    let three: Modules = &[("deep", PUT), ("util", bare), ("top", outer)];
    let main = on_map("use top\n", "return top.outer(m)");
    assert_refused("chain_three", &main, three, &["E2300"]);
    let statement = on_map("use util\n", "util.pass(m)\n    return 7");
    assert_build("chain_statement", &statement, two, 7);
    let number = "pub fn put(m: map<i64, i64>) -> i64 { return 6 }\n";
    let right: Modules = &[("deep", number), ("util", PASS), ("other", PUT)];
    let main = on_map("use util\n", "return util.pass(m)");
    assert_build("chain_number", &main, right, 6);
}

/// Catches: a method of an impl marked by its own name and not by the name it is called by.
#[test]
fn a_read_of_an_impl_method_of_another_file_is_refused() {
    let util = |end: &str| {
        format!(
            "pub struct T {{ n: i64 }}\npub trait G {{ fn put(self, m: map<i64, i64>) -> i64 }}\n\
             impl G for T {{ fn put(self: T, m: map<i64, i64>) -> i64 {{ {end} }} }}\n\
             pub fn make() -> T {{ return T {{ n: 1 }} }}\n"
        )
    };
    let main = on_map(
        "use util\n",
        "let t = util.make()\n    let x: i64 = t.put(m)\n    return x",
    );
    let bad = util("m.insert(1, 5)");
    assert_refused("impl_far", &main, &[("util", &bad)], &["E2300"]);
    let right = util("m.insert(1, 5)\n        return 4");
    assert_build("impl_far_right", &main, &[("util", &right)], 4);
}

const BAG: &str = "struct Bag { n: i64 }\n";
const UNTYPED: &str = "fn put() -> i64 {\n    let m = map_new()\n    m.insert(1, 5)\n}\n";

/// Catches: a function of the program named like the mutator alone, or a method of a record,
/// that hides the insert in a new map.
#[test]
fn an_untyped_map_is_refused_beside_an_own_insert() {
    let score = "fn score() -> i64 { let x: i64 = put()\n    return x }";
    for (name, own) in [
        (
            "plain",
            "fn insert(b: Bag, k: i64) -> i64 { return b.n + k }\n",
        ),
        (
            "method",
            "fn bag_insert(b: Bag, k: i64) -> i64 { return b.n + k }\n",
        ),
    ] {
        let main = format!("{BAG}{own}{UNTYPED}{score}");
        assert_refused(name, &main, &[], &["E2300"]);
    }
    let own = "fn insert(b: Bag, k: i64) -> i64 { return b.n + k }\n\
         fn score() -> i64 { let b = Bag { n: 2 }\n    return insert(b, 3) }";
    assert_build("own_insert", &format!("{BAG}{own}"), &[], 5);
    let other = "pub fn insert(a: i64, b: i64) -> i64 { return a + b }\n";
    let far = format!("use other\n{UNTYPED}pub fn far() -> i64 {{ return put() }}\n");
    let main = "use util\nfn score() -> i64 { return util.far() }";
    let modules: Modules = &[("other", other), ("util", &far)];
    assert_refused("untyped_far", main, modules, &["E2300"]);
}

/// Catches: a method call that ends a function of another file and is not followed.
#[test]
fn a_read_over_a_method_call_in_another_file_is_refused() {
    let util = format!(
        "pub {T}pub {METHOD}pub fn outer(mm: map<i64, i64>) -> i64 {{\n    \
         let t: T = T {{ m: mm }}\n    t.grow()\n}}\n"
    );
    let main = on_map("use util\n", "return util.outer(m)");
    assert_refused("far_method", &main, &[("util", &util)], &["E2300"]);
}

const PUSH: &str = "pub fn grow(v: array<i64>) -> i64 { v.push(1) }\n\
     pub fn mk() -> array<i64> { let a: array<i64> = []\n    return a }\n\
     pub struct B { v: array<i64> }\npub fn b_more(b: B) -> i64 { b.v.push(1) }\n\
     pub fn mb() -> B { return B { v: [] } }\n";

/// Catches: a push, by name or as a method, whose function stands in another file.
#[test]
fn a_read_of_a_push_in_another_file_is_refused() {
    let lib: Modules = &[("lib_a", PUSH)];
    let score = |body: &str| format!("use lib_a\nfn score() -> i64 {{\n    {body}\n}}");
    let read = score("let v = lib_a.mk()\n    let n = lib_a.grow(v)\n    return n");
    assert_refused("push_read", &read, lib, &["E2300"]);
    let method = score("let b = lib_a.mb()\n    let n = b.more()\n    return n");
    assert_refused("push_method", &method, lib, &["E2300"]);
    let drop =
        score("let v: array<i64> = []\n    lib_a.grow(v)\n    lib_a.grow(v)\n    return v.length");
    assert_build("push_dropped", &drop, lib, 2);
}

/// Catches: the push of a list taken for a call of the own method that does it.
#[test]
fn an_own_push_that_is_a_statement_builds() {
    let main = "struct Q { xs: array<i64> }\n\
        fn q_push(q: Q, x: i64) -> i64 { q.xs.push(x) }\n\
        fn q_len(q: Q) -> i64 { return q.xs.len() }\n\
        fn score() -> i64 {\n    let e: array<i64> = []\n    let q = Q { xs: e }\n    \
        q.push(1)\n    q.push(2)\n    q.push(3)\n    return q.len()\n}";
    assert_build("own_push_statement", main, &[], 3);
}
