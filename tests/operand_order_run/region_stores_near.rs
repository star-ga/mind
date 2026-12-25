// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Next to each form of `region_stores_kept.rs` that the analysis accepts, the same shape where
//! the stored value is read: each one is refused at the store. A submodule of
//! `operand_order_run`.

use super::region_stores::{OUTER, refused};
use crate::common::project_parity::{assert_refused, eval_passes};

/// Next to the three forms (the array written whole in each turn, a later store in another
/// element, a read of another element): the same shape, where the stored value is read.
#[test]
fn a_neighbour_of_a_kept_store_is_refused() {
    let region = "region { if c > 0 { a[0] = 5; } a[0] }";
    let turn = "for j in 0..2 { a = [1, 2]; let q: i64 = region { if j == 1 { a[0] = 5; } a[0] }; \
                r = r + q; }";
    let other = "region { if c > 0 { a[0] = 5; } r = a[0]; }";
    for (name, body, right) in [
        (
            "turn_read_after_the_loop",
            format!("{turn} return r + a[0];"),
            11,
        ),
        (
            "turn_borrowed",
            format!("let s = &a; {turn} return r + s[0];"),
            7,
        ),
        (
            "turn_write_in_an_arm",
            "for j in 0..2 { match j { 0 => { a = [1, 2]; }, _ => { }, } \
             let q: i64 = region { if j == 0 { a[0] = 5; } a[0] }; r = r + q; } return r;"
                .to_string(),
            10,
        ),
        (
            "later_store_reads_the_element",
            format!("r = {region}; a[1] = a[0]; return r + a[1];"),
            10,
        ),
        (
            "later_store_in_a_loop",
            format!("{other} for j in 0..2 {{ a[1] = 9; }} return r + a[0];"),
            10,
        ),
        (
            "later_store_at_an_index_of_the_run",
            format!("{other} a[c] = 9; return r + a[0];"),
            10,
        ),
        (
            "element_of_a_loop_variable",
            format!("{other} for i in 0..2 {{ r = r + a[i]; }} return r;"),
            12,
        ),
        (
            "element_of_a_copy",
            format!("{other} let b: [i64; 2] = a; return r + b[1];"),
            7,
        ),
        (
            "element_of_another_arm",
            format!("{other} return match c {{ 1 => r + a[0], _ => a[1] }};"),
            10,
        ),
        (
            "element_stored_under_a_condition",
            "region { if c > 1 { a[0] = 5; } } return a[0];".to_string(),
            1,
        ),
    ] {
        let main = format!("fn score() -> i64 {{ {OUTER} let mut r: i64 = 0; {body} }}");
        refused(&format!("next_{name}"), &main, "a[0] = 5", right);
    }
}

/// A record of the region that an outer place keeps is refused before the store is looked at.
#[test]
fn a_record_of_the_region_stored_outside_is_an_escape() {
    let record = "struct Q { x: i64 }\nfn score() -> i64 { let c: i64 = 1; \
                  let mut a: [Q; 2] = [Q { x: 1 }, Q { x: 2 }]; \
                  region { if c > 0 { a[0] = Q { x: 5 }; } } return a[0].x; }";
    let stem = "region_store_record";
    assert_refused(stem, record, &[], &["safety::region_escape"]);
    let (ok, log) = eval_passes(stem, record, &[], 5);
    assert!(ok, "{stem}: mindc test must give 5:\n{log}");
}
