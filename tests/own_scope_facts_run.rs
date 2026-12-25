// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A fact of a type or a name is read where the name is declared.
//!
//! Each right value is worked out from the source. A test names the change that turns it red.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_scope_facts_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::{Modules, assert_both, assert_build, assert_refused};
use scope_rows::values;

/// Red without the tuple arm of the field resolver: the first two rows give 10.
#[test]
fn a_tuple_let_gives_each_name_the_type_of_its_part() {
    values(
        "struct A { x: i64, y: i64 }\nstruct B { y: i64, x: i64 }\n\
         fn make() -> (B, i64) { return (B { y: 40, x: 9 }, 1); }\n\
         fn of_param(t: (B, i64)) -> i64 { let p = A { x: 1, y: 2 }; let (p, n) = t; return p.y + n; }\n",
        "
3 41 let p = A { x: 1, y: 2 }; let (p, n) = make(); return p.y + n;
3 41 let p = A { x: 1, y: 2 }; let t = make(); let (p, n) = t; return p.y + n;
3 41 return of_param(make());
3 41 let p = A { x: 1, y: 2 }; let (p, n) = (B { y: 40, x: 9 }, 1); return p.y + n;
// Another name: the outer record keeps its type.
3 4 let p = A { x: 1, y: c }; let (q, n) = make(); return p.y + n;
",
    );
}

/// Red without `own_byte`: the first three rows give the low bits of an address.
#[test]
fn a_method_named_byte_is_the_method_of_its_record() {
    values(
        "struct Cell { v: i64 }\nfn cell_byte(c: Cell) -> i64 { return c.v + 1; }\n\
         struct Holder { cell: Cell }\nfn cell(v: i64) -> Cell { return Cell { v: v }; }\n",
        "
41 42 let k = cell(c); return k.byte();
41 42 return cell(c).byte();
41 42 let h = Holder { cell: cell(c) }; return h.cell.byte();
// A value with no record keeps the built-in.
300 44 let k = c; return k.byte();
",
    );
}

/// Red with a collection sentinel that a program can write: the records are read as std
/// collections.
#[test]
fn a_record_with_the_name_of_a_collection_is_that_record() {
    values(
        "struct slice { len: i64, step: i64 }\nfn size(s: slice) -> i64 { return s.len; }\n\
         struct slice_mut { len: i64, step: i64 }\nfn size_mut(s: slice_mut) -> i64 { return s.len; }\n\
         struct vec { len: i64, step: i64 }\nfn size_vec(s: vec) -> i64 { return s.len; }\n\
         struct map { len: i64, step: i64 }\nfn size_map(s: map) -> i64 { return s.len; }\n\
         struct set { len: i64, step: i64 }\nfn size_set(s: set) -> i64 { return s.len; }\n\
         fn total(xs: &[i64]) -> i64 { return xs.len; }\n",
        "
4 4 return size(slice { len: c, step: 9 });
4 4 return size_mut(slice_mut { len: c, step: 9 });
4 4 return size_vec(vec { len: c, step: 9 });
4 4 return size_map(map { len: c, step: 9 });
4 4 return size_set(set { len: c, step: 9 });
// The std collections stay collections.
4 2 let mut xs: array<i64> = [c]; xs.push(c); return xs.len();
4 2 let xs: array<i64> = [c, c]; return total(&xs);
4 4 let mut m: map<i64, i64> = {}; m.insert(1, c); return m.get(1);
",
    );
}

/// Red without the shadowing of the loop variable: the mutating call is rebound to the loop
/// variable as to the collection of that name.
#[test]
fn a_loop_variable_hides_a_collection_of_its_name() {
    values(
        "struct Counter { n: i64 }\n\
         trait Addable { fn add(self, k: i64) -> i64 }\n\
         impl Addable for Counter { fn add(self, k: i64) -> i64 { return self.n + k } }\n\
         trait Pushable { fn push(self, k: i64) -> i64 }\n\
         impl Pushable for Counter { fn push(self, k: i64) -> i64 { return self.n + k } }\n",
        "
40 40 let mut a: set<i64> = {}; let cs: array<Counter> = [Counter { n: c }]; let mut r: i64 = 0; for a in cs { a.add(2); r = r + a.n; } return r + a.len;
40 40 let mut a: array<i64> = []; let cs: array<Counter> = [Counter { n: c }]; let mut r: i64 = 0; for a in cs { a.push(2); r = r + a.n; } return r + a.len;
// A loop over collections: its variable is one, as before.
3 2 let a: array<i64> = []; let vv: array<array<i64>> = [[c]]; let mut r: i64 = 0; for a in vv { a.push(1); r = r + a.len; } return r;
// The collection of the name is the same after the loop.
3 2 let mut a: array<i64> = [c]; for i in 0..1 { a.push(i); } return a.len();
",
    );
}

const WORDS: &str = "import std.string;\ntype Label = string;\npub enum Piece {\n    Text(Label),\n    \
    Stop,\n}\npub struct Item {\n    tag: Label,\n}\npub fn piece(c: i64) -> Piece {\n    \
    return Piece.Text(string_push_byte(string_new(), c));\n}\npub fn item(c: i64) -> Item {\n    \
    return Item { tag: string_push_byte(string_new(), c) };\n}\n";

/// Red without the owner's reading of a payload: the two texts are compared as handles.
#[test]
fn a_type_of_another_module_is_read_in_that_module() {
    let words: Modules = &[("words", WORDS)];
    let payload = "import words;\ntype Label = i64;\n\
        fn same(a: words.Piece, b: words.Piece) -> i64 {\n    match a {\n        \
        words.Piece.Text(x) => {\n            match b {\n                \
        words.Piece.Text(y) => { if x == y { return 1; } return 2; },\n                \
        words.Piece.Stop => { return 3; },\n            }\n        },\n        \
        words.Piece.Stop => { return 4; },\n    }\n}\n\
        fn score() -> i64 {\n    let n: Label = 0;\n    \
        return same(words.piece(107), words.piece(107)) + n;\n}";
    assert_both("own_scope_payload", payload, words, 1);
}

/// Red without the owner's reading of a parameter: the build accepts the program and compares
/// the handles.
#[test]
fn a_parameter_of_another_module_is_read_in_that_module() {
    let ids: Modules = &[(
        "ids",
        "type Key = i64;\npub fn same(a: Key, b: Key) -> i64 {\n    if a == b {\n        \
         return 1;\n    }\n    return 2;\n}\n",
    )];
    let main = "import ids;\nimport std.string;\ntype Key = string;\n\
        fn key() -> Key {\n    return string_push_byte(string_new(), 107);\n}\n\
        fn score() -> i64 {\n    return ids.same(key(), key());\n}";
    assert_refused("own_scope_parameter", main, ids, &["E2038"]);
}

const RATES: &str = "export { BASE }\nfn twice(x: i64) -> i64 {\n    return x * 2;\n}\n\
    const BASE: i64 = twice(20);\n";

/// Red without the gate of `const_calls`: the build gives 27, the constant worked out with the
/// reader's function. A function of one expression, also after `let` bindings, is written out in
/// the constant's module; one that assigns is refused.
#[test]
fn a_constant_that_calls_another_function_here_keeps_its_value_or_is_refused() {
    let rates: Modules = &[("rates", RATES)];
    let other = "import rates;\nfn twice(x: i64) -> i64 {\n    return x + 3;\n}\n\
        fn score() -> i64 {\n    return rates.BASE + twice(1);\n}";
    assert_both("own_scope_const", other, rates, 44);
    let bound: Modules = &[(
        "rates",
        "export { BASE }\nfn twice(x: i64) -> i64 {\n    let y: i64 = x * 2;\n    return y;\n}\n\
         const BASE: i64 = twice(20);\n",
    )];
    assert_both("own_scope_const_bound", other, bound, 44);
    let longer: Modules = &[(
        "rates",
        "export { BASE }\nfn twice(x: i64) -> i64 {\n    let mut y: i64 = x;\n    y = y * 2;\n    \
         return y;\n}\nconst BASE: i64 = twice(20);\n",
    )];
    assert_refused(
        "own_scope_const_longer",
        other,
        longer,
        &["BASE", "twice", "another function in this module"],
    );
    // The same function in both modules gives one value: nothing is refused.
    let twin = "import rates;\nfn twice(x: i64) -> i64 {\n    return x * 2;\n}\n\
        fn score() -> i64 {\n    return rates.BASE + twice(1);\n}";
    assert_build("own_scope_const_twin", twin, rates, 42);
    // The constant is not read.
    let unread = "import rates;\nfn twice(x: i64) -> i64 {\n    return x + 3;\n}\n\
        fn score() -> i64 {\n    return twice(1);\n}";
    assert_build("own_scope_const_unread", unread, rates, 4);
}
