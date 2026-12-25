// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `safety::region_escape` on every path out of a `region` block.
//!
//! A region frees its tracked allocations when it closes: when its body falls
//! through, and also when a `return` leaves it (the lowering closes every open
//! region frame before the `return`). So a region allocation that leaves its
//! region as the region's value, or as the value of a `return` anywhere in the
//! region body, gives the caller freed memory. The check must see both paths,
//! for a region at any depth of the fn body.

#![cfg(feature = "std-surface")]

use libmind::parser::parse;
use libmind::type_checker::{TypeEnv, check_module_types};

fn escape_diagnostics(src: &str) -> usize {
    let module = parse(src).unwrap_or_else(|e| panic!("parse: {e:?}\n{src}"));
    check_module_types(&module, src, &TypeEnv::default())
        .iter()
        .filter(|d| format!("{d:?}").contains("safety::region_escape"))
        .count()
}

/// (name, source): each one lets a region allocation out of its region.
const ESCAPES: &[(&str, &str)] = &[
    (
        "return of a bound allocation from an if",
        "fn f(n: i64) -> i64 {\n    let r = region {\n        let m = __mind_alloc(16);\n        if n >= 0 {\n            return m;\n        }\n        0\n    };\n    return r;\n}\n",
    ),
    (
        "return of a bound allocation as the last statement",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        return m;\n    }\n    return 0;\n}\n",
    ),
    (
        "return of an allocating call",
        "fn f(n: i64) -> i64 {\n    region {\n        return __mind_alloc(16);\n    }\n    return 0;\n}\n",
    ),
    (
        "return of an alias of an allocation",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        let q = m;\n        return q;\n    }\n    return 0;\n}\n",
    ),
    (
        "return of an outer region allocation from an inner region",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        region {\n            let k = 1;\n            if n >= k {\n                return m;\n            }\n            0\n        }\n        0\n    }\n    return 0;\n}\n",
    ),
    (
        "return from a loop inside a region",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        let mut i: i64 = 0;\n        while i < n {\n            i = i + 1;\n            if i == 3 {\n                return m;\n            }\n        }\n        0\n    }\n    return 0;\n}\n",
    ),
    (
        "return from a region inside a loop",
        "fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    while i < n {\n        i = i + 1;\n        region {\n            let m = __mind_alloc(16);\n            if i == 3 {\n                return m;\n            }\n        }\n    }\n    return 0;\n}\n",
    ),
    (
        "return of a record literal",
        "struct P { a: i64, b: i64 }\nfn f(n: i64) -> P {\n    region {\n        let p = P { a: n, b: 2 };\n        return p;\n    }\n    return P { a: 0, b: 0 };\n}\n",
    ),
    (
        "value of a region inside a loop",
        "fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut t: i64 = 0;\n    while i < n {\n        i = i + 1;\n        t = region {\n            let m = __mind_alloc(16);\n            m\n        };\n    }\n    return t;\n}\n",
    ),
];

/// (name, source): no region frees what these return.
const SAFE: &[(&str, &str)] = &[
    (
        "return of a scalar from a region",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        return n + 1;\n    }\n    return 0;\n}\n",
    ),
    (
        "return of an allocation made before the region",
        "fn f(n: i64) -> i64 {\n    let m = __mind_alloc(16);\n    region {\n        let k = __mind_alloc(8);\n        return m;\n    }\n    return 0;\n}\n",
    ),
    (
        "return of a name rebound after its region closed",
        "fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        0\n    }\n    let m = n;\n    return m;\n}\n",
    ),
];

#[test]
fn every_region_allocation_that_leaves_its_region_is_refused() {
    for (name, src) in ESCAPES {
        assert_eq!(
            escape_diagnostics(src),
            1,
            "{name}: want one safety::region_escape diagnostic:\n{src}"
        );
    }
}

#[test]
fn a_return_of_memory_no_region_frees_is_accepted() {
    for (name, src) in SAFE {
        assert_eq!(
            escape_diagnostics(src),
            0,
            "{name}: want no safety::region_escape diagnostic:\n{src}"
        );
    }
}
