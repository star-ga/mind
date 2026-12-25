// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another layout in a part of a tuple, an `Option` or a list has the warning that it
//! has in a field: a read of the part as the declared type can give a wrong value. Where the
//! orders of the fields are the same there is none.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test other_layout_in_a_part`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

const T: &str = "other_layout_in_a_part";

/// `{B}` is the type of the record that stands in the place of an `A`.
const PLACES: &[(&str, &str)] = &[
    (
        "taken_apart",
        "fn main() -> i64 { let t: (A, i64) = ({B} { y: 3, x: 4 }, 1); let (a, n) = t; return a.x; }",
    ),
    (
        "result",
        "fn f() -> (A, i64) { return ({B} { y: 3, x: 4 }, 1); }\n\
         fn main() -> i64 { let (a, n) = f(); return a.x; }",
    ),
    (
        "by_name",
        "fn main() -> i64 { let t = ({B} { y: 3, x: 4 }, 1); let u: (A, i64) = t; return u.0.x; }",
    ),
    (
        "option",
        "fn main() -> i64 { let o: Option<A> = Some({B} { y: 3, x: 4 }); return 0; }",
    ),
    (
        "list",
        "fn main() -> i64 { let v: array<(A, i64)> = [({B} { y: 3, x: 4 }, 1)]; return 0; }",
    ),
];

fn checked(stem: &str, body: &str, of: &str) -> (i32, String) {
    let body = body.replace("{B}", of);
    let src = format!("struct A {{ x: i64, y: i64 }}\nstruct B {{ y: i64, x: i64 }}\n{body}\n");
    legs::check(T, stem, &src)
}

const WORDS: &str = "a value of another type is stored here";

#[test]
fn a_record_of_another_layout_in_a_part_has_the_warning() {
    for (stem, body) in PLACES {
        let (rc, out) = checked(stem, body, "B");
        assert_eq!(rc, 0, "{stem}: {out}");
        assert!(out.contains(WORDS), "{stem}: no warning: {out}");
    }
}

#[test]
fn the_declared_record_in_a_part_has_none() {
    for (stem, body) in PLACES {
        let (rc, out) = checked(&format!("{stem}_right"), body, "A");
        assert_eq!(rc, 0, "{stem}: {out}");
        assert!(!out.contains(WORDS), "{stem}: a false warning: {out}");
    }
}
