// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The records that leave their region, and the code after the region that reads them.

use super::Form;

/// Refused: the form, with the value that is wanted once it is lowered (only the message reads
/// it), and the text of the line where the record leaves.
pub const REFUSED: &[(Form, &str)] = &[
    // 1. Stored in something older.
    (
        (
            "field",
            "let mut o: Two = Two { p: P { x: 1 }, n: 0 }\n region { o.p = P { x: 7 } }\n return o.p.x",
            7,
        ),
        "region { o.p = P { x: 7 } }",
    ),
    // 2. Assigned to an outer name.
    (
        (
            "struct",
            "let mut p: P = P { x: 1 }\n region { p = P { x: 7 } }\n return p.x",
            7,
        ),
        "region { p = P { x: 7 } }",
    ),
    (
        (
            "tuple",
            "let mut t: (i64, i64) = (1, 2)\n region { t = (3, 4) }\n return t.0 * 10 + t.1",
            34,
        ),
        "region { t = (3, 4) }",
    ),
    (
        (
            "enum",
            "let mut e: E = E::B\n region { e = E::A(7) }\n return num(e)",
            7,
        ),
        "region { e = E::A(7) }",
    ),
    (
        (
            "branch",
            "let mut p: P = P { x: 1 }\n region { let q: P = P { x: 7 }\n if q.x == 7 { p = q } }\n return p.x",
            7,
        ),
        "region { let q: P",
    ),
    (
        (
            "loop",
            "let mut p: P = P { x: 1 }\n region { let q: P = P { x: 7 }\n let mut i: i64 = 0\n while i < 2 { p = q\n i = i + 1 } }\n return p.x",
            7,
        ),
        "region { let q: P",
    ),
    // 3. The value of the region, or a part of it.
    (
        ("value", "let p: P = region { P { x: 7 } }\n return p.x", 7),
        "= region { P",
    ),
    (
        (
            "part",
            "let p: P = region { let o: Two = Two { p: P { x: 7 }, n: 1 }\n o.p }\n return p.x",
            7,
        ),
        "= region { let o: Two",
    ),
    (("result", "let p: P = made()\n return p.x", 7), "fn made()"),
    (
        ("returned_region", "let p: P = given()\n return p.x", 7),
        "fn given()",
    ),
    // 4. Given to a function.
    (
        (
            "through_a_call",
            "let p: P = region { same(P { x: 7 }) }\n return p.x",
            7,
        ),
        "= region { same(",
    ),
    // 5. Bound to a name, or part of another record that leaves.
    (
        (
            "name",
            "let mut p: P = P { x: 1 }\n region { let q: P = P { x: 7 }\n let r: P = q\n p = r }\n return p.x",
            7,
        ),
        "region { let q: P",
    ),
    (
        (
            "inside_another",
            "let mut o: Two = Two { p: P { x: 1 }, n: 0 }\n region { let q: P = P { x: 7 }\n o = Two { p: q, n: 5 } }\n return both(o)",
            75,
        ),
        "region { let q: P",
    ),
    (
        (
            "stored_in_another",
            "let mut p: P = P { x: 1 }\n region { let o: Two = Two { p: P { x: 2 }, n: 0 }\n o.p = P { x: 7 }\n p = o.p }\n return p.x",
            7,
        ),
        "region { let o: Two",
    ),
    (
        (
            "two_regions",
            "let mut p: P = P { x: 1 }\n region { region { p = P { x: 7 } }\n let q: P = P { x: 3 } }\n return p.x",
            7,
        ),
        "region { region {",
    ),
    (
        (
            "address",
            "let mut a: i64 = 0\n region { a = __mind_alloc(8)\n let w: i64 = __mind_store_i64(a, 7) }\n return __mind_load_i64(a)",
            7,
        ),
        "region { a = __mind_alloc(8)",
    ),
    // 6. The way is one of several, so what the field had may still be there.
    (
        (
            "older_record_stored_in_a_branch",
            "let c: i64 = 1\n let old: P = P { x: 3 }\n let mut p: P = P { x: 1 }\n region { let o: Two = Two { p: P { x: 7 }, n: 0 }\n if c > 5 { o.p = old }\n p = o.p }\n return p.x",
            7,
        ),
        "region { let o: Two",
    ),
    (
        (
            "stored_in_a_branch",
            "let c: i64 = 1\n let old: P = P { x: 3 }\n let mut p: P = P { x: 1 }\n region { let q: P = P { x: 7 }\n let o: Two = Two { p: old, n: 0 }\n if c > 0 { o.p = q }\n p = o.p }\n return p.x",
            7,
        ),
        "region { let q: P",
    ),
    (
        (
            "value_of_an_if",
            "let c: i64 = 1\n let old: P = P { x: 3 }\n let mut p: P = P { x: 1 }\n region { let q: P = P { x: 7 }\n p = if c > 0 { q } else { old } }\n return p.x",
            7,
        ),
        "region { let q: P",
    ),
    (
        (
            "alias_of_an_older_record",
            "let o: Two = Two { p: P { x: 1 }, n: 0 }\n let a: Two = o\n region { a.p = P { x: 7 } }\n return o.p.x",
            7,
        ),
        "region { a.p = P",
    ),
    // 7. A `break` or a `continue` gives the record to the loop around the region. The end of the
    // outer region frees what the inner one left.
    (
        (
            "break",
            "let old: P = P { x: 1 }\n let mut p: P = old\n region { let mut i: i64 = 0\n while i < 3 { region { let q: P = P { x: 7 }\n if q.x > 0 { p = q\n if i == 0 { break }\n p = old } }\n i = i + 1 } }\n return p.x",
            7,
        ),
        "region { let mut i: i64 = 0",
    ),
    (
        (
            "continue",
            "let old: P = P { x: 1 }\n let mut p: P = old\n region { let mut i: i64 = 0\n while i < 1 { i = i + 1\n region { let q: P = P { x: 7 }\n if q.x > 0 { p = q\n if i == 1 { continue }\n p = old } } } }\n return p.x",
            7,
        ),
        "region { let mut i: i64 = 0",
    ),
];

/// Not refused: the region frees none of what leaves it, and each form keeps its value.
pub const KEPT: &[Form] = &[
    (
        "push",
        "let mut a: array<P> = []\n region { a.push(P { x: 7 }) }\n let z: i64 = fill()\n let p: P = a.get(0)\n return p.x + z",
        7,
    ),
    (
        "insert",
        "let mut m: map<i64, P> = {}\n region { m = m.insert(1, P { x: 7 }) }\n let z: i64 = fill()\n let p: P = m.get(1)\n return p.x + z",
        7,
    ),
    (
        "kept_by_a_call",
        "let mut o: Two = Two { p: P { x: 1 }, n: 0 }\n region { let k: i64 = put(o, P { x: 7 }) }\n let z: i64 = fill()\n return o.p.x + z",
        7,
    ),
    (
        "offset_of_a_loop",
        "let mut out: i64 = 0\n region { let a: i64 = __mind_alloc(16)\n let q: i64 = __mind_alloc(8)\n let s: i64 = __mind_store_i64(q, 7)\n let t: i64 = __mind_store_i64(a, 0)\n let u: i64 = __mind_store_i64(a + 8, q)\n let mut k: i64 = 0\n while k < 16 { out = __mind_load_i64(a + k)\n k = k + 8 } }\n let z: i64 = fill()\n return __mind_load_i64(out) + z",
        7,
    ),
    (
        "two_halves",
        "let mut out: i64 = 0\n region { let a: i64 = __mind_alloc(8)\n let q: i64 = __mind_alloc(8)\n let s: i64 = __mind_store_i64(q, 7)\n let t: i64 = __mind_store_i64(a, q)\n out = __mind_load_i32(a + 4) * 4294967296 + __mind_load_i32(a) }\n let z: i64 = fill()\n return __mind_load_i64(out) + z",
        7,
    ),
];
