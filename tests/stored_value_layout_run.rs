// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Values that stay accepted at a place with a declared type: a value of another plain enum, which
//! is its number, and a record of the same layout under another name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_build, assert_wrong_program};

/// Two plain enums with other variant names.
const TWO_ENUMS: &str = "enum A { P, Q }\nenum B { R, S }\n";

/// `(name, program)` after [`TWO_ENUMS`]: `B::S` is the number 1, which `A` reads as `A::Q`.
const OTHER_ENUM: &[(&str, &str)] = &[
    (
        "binding",
        r#"fn score() -> i64 { let a: A = B::S; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "assignment",
        r#"fn score() -> i64 { let mut a: A = A::P; a = B::S; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "argument",
        r#"fn f(a: A) -> i64 { return match a { A::P => 1, A::Q => 2, }; }
fn score() -> i64 { return f(B::S); }"#,
    ),
    (
        "field",
        r#"struct H { a: A }
fn score() -> i64 { let h: H = H { a: B::S }; let a: A = h.a; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "result",
        r#"fn mk() -> A { return B::S; }
fn score() -> i64 { let a: A = mk(); return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "from_a_name",
        r#"fn score() -> i64 { let b: B = B::S; let a: A = b; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "push",
        r#"fn score() -> i64 { let mut v: array<A> = []; v.push(B::S); let a: A = v[0]; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
    (
        "literal",
        r#"fn score() -> i64 { let v: array<A> = [B::S]; let a: A = v[0]; return match a { A::P => 1, A::Q => 2, }; }"#,
    ),
];

/// Two records of one field each, with one layout.
const TWO_RECORDS: &str = "struct N { v: i64 }\nstruct M { v: i64 }\n";

/// `(name, program, score)` after [`TWO_RECORDS`]: each record is read at the same place.
const SAME_LAYOUT: &[(&str, &str, i64)] = &[
    (
        "nested",
        r#"struct A { p: N }
struct B { p: M }
struct C { q: A }
struct D { q: B }
fn score() -> i64 { let c: C = D { q: B { p: M { v: 7 } } }; return c.q.p.v; }"#,
        7,
    ),
    (
        "alias",
        r#"type K = M;
type L = K;
fn score() -> i64 { let n: N = L { v: 8 }; return n.v; }"#,
        8,
    ),
    (
        "array_field",
        r#"struct A { p: array<N> }
struct B { p: array<M> }
fn score() -> i64 { let a: A = B { p: [M { v: 3 }, M { v: 4 }] }; let n: N = a.p[1]; return n.v; }"#,
        4,
    ),
    (
        "tuple_field",
        r#"struct A { p: (N, i32) }
struct B { p: (M, i64) }
fn score() -> i64 { let a: A = B { p: (M { v: 6 }, 1) }; let t: (N, i32) = a.p; let n: N = t.0; return n.v; }"#,
        6,
    ),
    (
        "list_of_itself",
        r#"struct L { n: i64, kids: array<L> }
struct K { n: i64, kids: array<K> }
fn score() -> i64 { let a: L = K { n: 4, kids: [K { n: 3, kids: [] }] }; let k: L = a.kids[0]; return a.n * 10 + k.n; }"#,
        43,
    ),
    (
        "other_field_name",
        r#"struct W { w: i64 }
fn score() -> i64 { let a: W = M { v: 9 }; return a.w; }"#,
        9,
    ),
    (
        "other_integer_type",
        r#"struct A { x: i64 }
struct B { x: i32 }
fn score() -> i64 { let mut v: array<A> = []; v.push(B { x: 4 }); let a: A = v[0]; return a.x; }"#,
        4,
    ),
    (
        "reference_field",
        r#"struct A { p: &N }
struct B { p: M }
fn score() -> i64 { let a: A = B { p: M { v: 5 } }; let n: N = a.p; return n.v; }"#,
        5,
    ),
    (
        "vec_field",
        r#"struct A { x: Vec<i64> }
struct B { x: array<i64> }
fn score() -> i64 { let a: A = B { x: [4, 5] }; return a.x[1]; }"#,
        5,
    ),
];

/// A module with a record and a plain enum.
const BASE: &[(&str, &str)] = &[("base", "pub struct S { pub a: i64 }\npub enum C { R, G }")];

/// `(name, program, score)` with [`BASE`]: a field of a type of another module.
const OF_A_MODULE: &[(&str, &str, i64)] = &[
    (
        "module_record_field",
        r#"import base;
struct T { a: i64 }
struct A { x: base.S }
struct B { x: T }
fn score() -> i64 { let a: A = B { x: T { a: 4 } }; return a.x.a; }"#,
        4,
    ),
    (
        "module_enum_field",
        r#"import base;
enum E { X, Y }
struct A { x: E }
struct B { x: base.C }
fn score() -> i64 { let a: A = B { x: base.C::G }; return match a.x { E::X => 1, E::Y => 2, }; }"#,
        2,
    ),
];

#[test]
fn a_value_of_another_plain_enum_is_its_number() {
    for (name, program) in OTHER_ENUM {
        let program = format!("{TWO_ENUMS}{program}");
        assert_build(&format!("other_enum_{name}"), &program, &[], 2);
    }
    // Other order of the same names: `B::Q` is the number 0, which `A` reads as `A::P`.
    assert_build(
        "other_enum_other_order",
        r#"enum A { P, Q }
enum B { Q, P }
fn score() -> i64 { let a: A = B::Q; return match a { A::P => 1, A::Q => 2, }; }"#,
        &[],
        1,
    );
}

#[test]
fn a_record_of_the_same_layout_and_another_name_is_refused() {
    for (name, program, _) in SAME_LAYOUT {
        let program = format!("{TWO_RECORDS}{program}");
        assert_wrong_program(&format!("same_layout_{name}"), &program, &[], "E2001");
    }
    for (name, program, _) in OF_A_MODULE {
        assert_wrong_program(&format!("same_layout_{name}"), program, BASE, "E2001");
    }
}
