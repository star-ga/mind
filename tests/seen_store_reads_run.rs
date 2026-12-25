// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The read of a function that gives a number and ends with a store is refused (E2300) where
//! the collection is SEEN. A program whose last method is its own keeps its value.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test seen_store_reads_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, assert_refused};

const BAG: &str = "pub struct Bag { n: i64 }\n\
    pub fn bag_insert(b: Bag, k: i64) -> i64 { return b.n + k }\n\
    pub fn mk() -> Bag { return Bag { n: 3 } }\n";
const PUT: &str = "pub fn put(m: map<i64, i64>) -> i64 { m.insert(1, 5) }\n";
const ON_MAP: &str = "fn score() -> i64 {\n    let mm: map<i64, i64> = map_new()\n    return ";

/// Catches: a method of a record of a third file taken for a store.
#[test]
fn an_own_method_of_a_third_file_keeps_its_value() {
    let main = "use util\nuse bag\nfn score() -> i64 { return util.f(bag.mk()) }";
    for (name, f) in [
        ("third", "b.insert(4)"),
        ("third_let", "let c: bag.Bag = b\n    c.insert(4)"),
    ] {
        let util = format!("use bag\npub fn f(b: bag.Bag) -> i64 {{ {f} }}\n");
        assert_build(name, main, &[("util", &util), ("bag", BAG)], 7);
    }
}

/// Catches: a local that hides a function of another file, and an own `map_new`.
#[test]
fn a_name_of_the_program_is_what_it_declares() {
    let util = "use deep\npub fn pass(x: i64) -> i64 { let put = |x; y: i64| -> i64 \
                { return x + y; };\n    put(6) }\n";
    let main = "use util\nfn score() -> i64 { return util.pass(3) }";
    assert_build("closure_name", main, &[("util", util), ("deep", PUT)], 9);
    let own = "struct Bag { n: i64 }\nfn bag_insert(b: Bag, k: i64) -> i64 { return b.n + k }\n\
               fn map_new() -> Bag { return Bag { n: 3 } }\nfn put() -> i64 { let m = map_new()\n    \
               m.insert(4) }\nfn score() -> i64 { return put() }";
    assert_build("own_map_new", own, &[], 7);
}

/// Catches: a call without an import, behind `use .. as` and into a folder that is not followed.
#[test]
fn a_store_behind_each_form_of_a_call_is_refused() {
    let bare = "pub fn pass(m: map<i64, i64>) -> i64 { put(m) }\n";
    let main = format!("use util\nuse deep\n{ON_MAP}util.pass(mm)\n}}");
    assert_refused(
        "not_imported",
        &main,
        &[("util", bare), ("deep", PUT)],
        &["E2300"],
    );
    let main = format!("use util as u\n{ON_MAP}u.put(mm)\n}}");
    assert_refused("as_direct", &main, &[("util", PUT)], &["E2300"]);
    let inner = "use deep as d\npub fn pass(m: map<i64, i64>) -> i64 { d.put(m) }\n";
    let main = format!("use util\n{ON_MAP}util.pass(mm)\n}}");
    assert_refused(
        "as_inner",
        &main,
        &[("util", inner), ("deep", PUT)],
        &["E2300"],
    );
    let main = format!("use lib.util\n{ON_MAP}util.put(mm)\n}}");
    assert_refused("folder", &main, &[("lib/util", PUT)], &["E2300"]);
}

/// Catches: an own `insert` anywhere that hides the store into a map or a list that is seen.
#[test]
fn a_seen_collection_beside_an_own_insert_is_refused() {
    let far = format!("{BAG}pub fn f(m: map<i64, i64>) -> i64 {{ m.insert(4, 5) }}\n");
    let main = format!("use util\n{ON_MAP}util.f(mm)\n}}");
    assert_refused("far_beside_own", &main, &[("util", &far)], &["E2300"]);
    let fresh = format!("{BAG}pub fn fresh() -> map<i64, i64> {{ return map_new() }}\n");
    let main = "use util\nfn put() -> i64 { let q = util.fresh()\n    q.insert(1, 5) }\n\
                fn score() -> i64 { return put() }";
    assert_refused("far_result", main, &[("util", &fresh)], &["E2300"]);
    let own = "struct Bag { n: i64 }\nstruct T { m: map<i64, i64> }\nstruct O { t: T }\n\
               fn bag_insert(b: Bag, k: i64) -> i64 { return b.n + k }\n";
    for (name, items) in [
        ("nested", "fn put(o: O) -> i64 { o.t.m.insert(1, 5) }\n"),
        (
            "copied",
            "fn put(o: O) -> i64 { let q = o.t.m\n    q.insert(1, 5) }\n",
        ),
        (
            "result",
            "fn fresh() -> map<i64, i64> { return map_new() }\n\
             fn put(o: O) -> i64 { let q = fresh()\n    q.insert(1, 5) }\n",
        ),
        (
            "inner",
            "fn put(o: O) -> i64 { let m = Bag { n: 3 }\n    { let m = map_new()\n    m.insert(1, 5) } }\n",
        ),
    ] {
        let main = format!("{own}{items}{ON_MAP}put(O {{ t: T {{ m: mm }} }})\n}}");
        assert_refused(name, &main, &[], &["E2300"]);
    }
}

/// Catches: a function of another file that stores on one way only refused where it is read.
#[test]
fn a_store_on_one_way_of_another_file_keeps_the_value() {
    let call = "use util\nfn score() -> i64 {\n    let v: array<i64> = []\n    \
                return util.note(5, v)\n}";
    for (name, f) in [
        ("far_one_way_if", "if k > 0 { k } else { v.push(0) }"),
        ("far_one_way_return", "if k > 0 { return k }\n    v.push(0)"),
    ] {
        let util = format!("pub fn note(k: i64, v: array<i64>) -> i64 {{ {f} }}\n");
        assert_build(name, call, &[("util", &util)], 5);
    }
    let guard = "pub fn guard(x: i64, errs: array<i64>) -> i64 {\n    \
                 if x < 0 { errs.push(x) } else { return x }\n}\n";
    let main = "use w\nfn score() -> i64 {\n    let v: array<i64> = []\n    \
                let ok = w.guard(9, v)\n    if ok > 0 { return ok }\n    return 1\n}";
    assert_build("far_if_stmt", main, &[("w", guard)], 9);
    let db = "pub struct Db { rows: map<i64, i64> }\n\
              pub fn open() -> Db { let m: map<i64, i64> = map_new()\n    return Db { rows: m } }\n\
              pub fn put(d: Db, k: i64, v: i64) -> i64 {\n    if v < 0 { return -1 }\n    \
              d.rows.insert(k, v)\n}\n";
    let main = "use db\nfn score() -> i64 {\n    let d = db.open()\n    \
                if db.put(d, 1, -5) == -1 { return 7 }\n    return 0\n}";
    assert_build("far_put_err", main, &[("db", db)], 7);
    let each = "pub fn note(k: i64, v: array<i64>) -> i64 { if k > 0 { v.push(k) } else \
                { v.push(0) } }\n";
    assert_refused("far_each_way", call, &[("util", each)], &["E2300"]);
}
