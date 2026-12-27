// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A region that assigns outer variables is refused with `E6009` when the text reads one of them
//! again and the value cannot be handed over: several of them, or a region that has a value of its
//! own. A record, tuple or sum type made inside it that goes to an outer array, or to an outer name
//! that may be read after the region, is refused with `safety::region_escape`; an address in a name
//! where the read is certain, and with a warning where it is not seen.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_exit_reads_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;

use common::project_parity::{assert_both, assert_build, assert_refused, check};
use refused_at::assert_leaves_refused;

const AB: &str = "let mut a: i64 = 0; let mut b: i64 = 0;";
const RAW: &str = "#[raw_memory]\n";

fn score(attr: &str, items: &str, body: &str) -> String {
    format!("{items}{attr}fn score() -> i64 {{ {body} }}")
}

/// An address in a name from outside: nothing is said where the name is not read again, a warning
/// where that is not seen, and a certain read is refused. Red when `after` gives one answer.
#[test]
fn an_address_in_a_name_from_outside_is_judged_by_its_next_use() {
    let made =
        "region { p = __mind_alloc(8); __mind_store_i64(p, 3); out[0] = __mind_load_i64(p); }";
    let main = |rest: &str| {
        let body = format!("let mut p: i64 = 0; let out: array<i64> = [0]; {made} {rest}");
        score(RAW, "", &body)
    };
    let warning = "an address made in this region is assigned to a name from outside";
    for (name, rest, want, warns) in [
        ("address_unread", "return out[0];", 3, false),
        ("address_replaced", "p = 4; return out[0] + p;", 7, false),
        (
            "address_compared",
            "if p == 1 { return 9; } return out[0];",
            3,
            true,
        ),
    ] {
        assert_build(name, &main(rest), &[], want);
        let (status, said) = check(&format!("{name}_said"), &main(rest), &[]);
        assert_eq!(
            (status, said.contains(warning)),
            (0, warns),
            "{name}: {said}"
        );
    }
    let read = main("return __mind_load_i64(p);");
    assert_leaves_refused("address_read", &read, "region {", 3);
}

/// A payload that is a number leaves the region, one that is a record does not, and a number that
/// may be an address stays refused. Red when each payload counts as an address.
#[test]
fn a_number_out_of_a_variant_is_no_address() {
    let items = "struct P { x: i64 }\nenum E { A(i64), B(i64) }\nenum R { P2(P), N(i64) }\n";
    let of = |make: &str, arms: &str| {
        let body =
            format!("let r = region {{ {make} let k = match e {{ {arms} }}; k }}; return r;");
        score("", items, &body)
    };
    let number = of("let e = E::A(3);", "E::A(v) => v, _ => 4,");
    assert_both("payload_number", &number, &[], 3);
    let add = of("let e = R::N(3);", "R::N(v) => v + 1, _ => 4,");
    assert_both("payload_beside_a_record", &add, &[], 4);
    let record = score(
        "",
        items,
        "let q: P = region { let e = R::P2(P { x: 3 }); let k = match e { R::P2(v) => v, _ => P { x: 4 }, }; k }; return q.x;",
    );
    assert_leaves_refused("payload_record", &record, "region {", 3);
    let address = "let p: i64 = region { let a: i64 = __mind_alloc(8); __mind_store_i64(a, 3); \
                   let e = E::A(a); let k = match e { E::A(v) => v, _ => 0, }; k }; \
                   return __mind_load_i64(p);";
    assert_leaves_refused(
        "payload_address",
        &score(RAW, items, address),
        "region {",
        3,
    );
}

#[test]
fn a_name_that_no_code_reads_again_needs_no_exit() {
    let raw: [(&str, &str, i64); 3] = [
        (
            "count_then_store",
            "let mut i: i64 = 0; let mut sum: i64 = 0; let out: array<i64> = [0]; \
             region { while i < 3 { sum = sum + i; i = i + 1; } out[0] = sum; } return out[0];",
            3,
        ),
        (
            "region_in_loop",
            "let mut i: i64 = 0; let mut p: i64 = 0; let mut sum: i64 = 0; \
             let out: array<i64> = [0]; while i < 3 { region { p = __mind_alloc(8); \
             sum = i + 1; __mind_store_i64(p, out[0] + sum); out[0] = __mind_load_i64(p); } \
             i = i + 1; } return out[0];",
            6,
        ),
        (
            "two_addresses",
            "let mut p: i64 = 0; let mut q: i64 = 0; let out: array<i64> = [0]; \
             region { p = __mind_alloc(8); q = __mind_alloc(8); __mind_store_i64(p, 3); \
             __mind_store_i64(q, 4); \
             out[0] = __mind_load_i64(p) * 10 + __mind_load_i64(q); } return out[0];",
            34,
        ),
    ];
    for (name, body, want) in raw {
        assert_build(name, &score(RAW, "", body), &[], want);
    }
    let rows: [(&str, &str, i64); 9] = [
        (
            "stored",
            "let out: array<i64> = [0]; region { a = 7; b = 8; out[0] = a + b; } return out[0];",
            15,
        ),
        (
            "value_of_one",
            "let v: i64 = region { a = 7; a + 1 }; return v;",
            8,
        ),
        (
            "value_of_two",
            "let v: i64 = region { a = 7; b = 2; a + b }; return v;",
            9,
        ),
        ("none", "region { a = 7; b = 8; } return 4;", 4),
        (
            "written_again",
            "region { a = 7; b = 8; } a = 1; b = 2; return a + b;",
            3,
        ),
        (
            "another_of_that_name",
            "region { a = 7; b = 8; } let c: i64 = 9; if c == 9 { let a: i64 = 9; return a; } \
             return 0;",
            9,
        ),
        (
            "written_in_a_branch_of_both",
            "let c: i64 = 1; region { a = 7; b = 8; } if c == 1 { a = 1; } else { a = 2; } \
             return a;",
            1,
        ),
        (
            "written_first_each_turn",
            "let mut s: i64 = 0; let mut k: i64 = 0; \
             while k < 3 { region { a = k; b = a + 1; s = s + b; } k = k + 1; } return s;",
            6,
        ),
        (
            "written_first_in_a_for",
            "let out: array<i64> = [0]; \
             for k in 0..3 { region { a = k; b = a + 1; out[0] = out[0] + b; } } return out[0];",
            6,
        ),
    ];
    for (name, body, want) in rows {
        assert_both(name, &score("", "", &format!("{AB} {body}")), &[], want);
    }
}

#[test]
fn the_one_name_that_is_read_again_is_carried() {
    let rows: [(&str, &str, i64); 9] = [
        ("first", "region { a = 7; b = 8; } return a;", 7),
        ("second", "region { a = 7; b = 8; } return b;", 8),
        ("tail", "region { a = 7; b = 8; } a", 7),
        ("compound", "region { a = 7; b = 8; } b += 1; return b;", 9),
        (
            "next_turn",
            "let mut k: i64 = 0; while k < 3 { region { a = a + 1; b = k; } k = k + 1; } return a;",
            3,
        ),
        (
            "condition_of_the_loop",
            "let mut k: i64 = 0; while a < 3 { region { a = k + 1; b = k; } k = k + 1; } return k;",
            3,
        ),
        (
            "after_break",
            "let mut k: i64 = 0; while k < 3 { region { a = 5; b = 6; } if k == 0 { break; } \
             a = 0; k = k + 1; } return a;",
            5,
        ),
        (
            "after_continue",
            "let mut k: i64 = 0; let mut s: i64 = 0; while k < 3 { s = s + a; k = k + 1; \
             region { a = 5; b = 6; } if k < 3 { continue; } a = 0; } return s;",
            10,
        ),
        (
            "written_in_one_branch",
            "let c: i64 = 0; region { a = 7; b = 8; } if c == 1 { a = 1; } return a;",
            7,
        ),
    ];
    for (name, body, want) in rows {
        assert_both(name, &score("", "", &format!("{AB} {body}")), &[], want);
    }
    // `mindc test` reads a captured name late: the build is the judge of a closure.
    let closure = "region { a = 7; b = 1; } let g = |a; x: i64| -> i64 { x + a }; return g(1);";
    assert_build(
        "closure",
        &score("", "", &format!("{AB} {closure}")),
        &[],
        8,
    );
}

#[test]
fn a_region_that_cannot_hand_over_what_is_read_is_refused_by_name() {
    let rows: [(&str, &str, &str); 6] = [
        ("both", "region { a = 7; b = 8; } return a + b;", "`a`, `b`"),
        (
            "both_next_turn",
            "let mut k: i64 = 0; while k < 3 { region { a = a + 1; b = b + a; } k = k + 1; } \
             return b;",
            "`a`, `b`",
        ),
        (
            "value_and_name",
            "let v: i64 = region { a = 7; 1 }; return a + v;",
            "`a`",
        ),
        (
            "value_in_a_loop",
            "let mut s: i64 = 0; let mut k: i64 = 0; \
             while k < 2 { s = s + region { a = a + 1; 1 }; k = k + 1; } return s;",
            "`a`",
        ),
        // The jump leaves an arm whose own name hides the variable.
        (
            "behind_a_jump_of_an_arm",
            "let mut k: i64 = 0; while k < 3 { k = k + 1; region { a = k; b = b + 1; } \
             match Some(k) { Some(a) => { if a == 2 { break; } }, None => {}, } a = 0; } \
             return a + b;",
            "`a`, `b`",
        ),
        (
            "borrowed_after",
            "region { a = 7; b = 8; } let p = &b; return a;",
            "`a`, `b`",
        ),
    ];
    for (name, body, named) in rows {
        let main = score("", "", &format!("{AB} {body}"));
        assert_refused(name, &main, &[], &["E6009", "assigns", named]);
    }
}

const RECORDS: &str = "struct S { a: [i64; 2], k: i64 }\nstruct Q { x: i64, y: i64 }\n\
                       enum E { N, V(i64) }\nenum C { R, G }\n\
                       fn mk() -> Q { return Q { x: 1, y: 5 }; }\n";
const S0: &str = "let mut s: S = S { a: [0, 0], k: 3 };";
const Q0: &str = "let mut q: Q = Q { x: 0, y: 3 };";
const READ_S: &str = "return s.a[0] * 10 + s.k;";
const READ_Q: &str = "return q.x * 10 + q.y;";

#[test]
fn a_record_made_in_the_region_and_read_after_it_is_refused() {
    let with_array = "s = S { a: [1, 2], k: 5 };";
    let plain = "q = Q { x: 1, y: 5 };";
    let mut rows: Vec<(String, String, i64)> = Vec::new();
    for (name, inside) in [
        ("array_direct", with_array.to_string()),
        ("array_branch", format!("if 1 == 1 {{ {with_array} }}")),
        (
            "array_loop",
            format!("let mut i: i64 = 0; while i < 2 {{ {with_array} i = i + 1; }}"),
        ),
        ("array_block", format!("{{ {with_array} }}")),
        (
            "array_local",
            "let v: S = S { a: [1, 2], k: 5 }; s = v;".to_string(),
        ),
    ] {
        rows.push((
            name.into(),
            format!("{S0} region {{ {inside} }} {READ_S}"),
            15,
        ));
    }
    for (name, inside) in [
        ("plain_direct", plain),
        ("plain_call", "q = mk();"),
        ("plain_local", "let v: Q = Q { x: 1, y: 5 }; q = v;"),
    ] {
        rows.push((
            name.into(),
            format!("{Q0} region {{ {inside} }} {READ_Q}"),
            15,
        ));
    }
    rows.push((
        "tuple".into(),
        "let mut t: (i64, i64) = (0, 3); region { t = (1, 5); } return t.0 * 10 + t.1;".into(),
        15,
    ));
    rows.push((
        "sum".into(),
        "let mut e: E = E.N; region { e = E.V(15); } \
         return match e { E.V(v) => v, _ => 0, };"
            .into(),
        15,
    ));
    rows.push((
        "option".into(),
        "let mut o: Option<i64> = None; region { o = Some(15); } return o.unwrap_or(3);".into(),
        15,
    ));
    rows.push((
        "inner_region".into(),
        format!("let out: array<i64> = [0]; region {{ {Q0} region {{ {plain} }} out[0] = q.x; }} return out[0];"),
        1,
    ));
    // The region frees nothing of what a call or an `Option` makes.
    for (name, body, want) in &rows {
        let main = score("", RECORDS, body);
        if ["plain_call", "option"].contains(&name.as_str()) {
            assert_both(name, &main, &[], *want);
        } else {
            assert_leaves_refused(name, &main, "region {", *want);
        }
    }
}

#[test]
fn a_record_that_stays_right_is_kept() {
    let rows = [
        (
            "unread",
            format!("{S0} region {{ s = S {{ a: [1, 2], k: 5 }}; }} return 4;"),
            4,
        ),
        (
            "read_inside",
            format!(
                "{S0} let out: array<i64> = [0]; \
                 region {{ s = S {{ a: [1, 2], k: 5 }}; out[0] = s.a[0] * 10 + s.k; }} \
                 return out[0];"
            ),
            15,
        ),
        (
            "from_outside",
            format!("let o: S = S {{ a: [1, 2], k: 5 }}; {S0} region {{ s = o; }} {READ_S}"),
            15,
        ),
        (
            "no_payload",
            "let mut c: C = C.R; region { c = C.G; } return match c { C.G => 15, _ => 3, };"
                .to_string(),
            15,
        ),
        (
            "value_of_a_record",
            "let v: i64 = region { let q: Q = mk(); q.x * 10 + q.y }; return v;".to_string(),
            15,
        ),
    ];
    for (name, body, want) in &rows {
        assert_both(name, &score("", RECORDS, body), &[], *want);
    }
}
