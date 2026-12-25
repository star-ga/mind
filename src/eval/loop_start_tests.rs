// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which variables get an id of their own before a loop.

use crate::ir::{Instr, ValueId};

/// The names that the first loop of `main` carries, each with its id before the loop.
fn starts(body: &str) -> Vec<(String, ValueId)> {
    fn first(instrs: &[Instr]) -> Option<Vec<(String, ValueId)>> {
        instrs.iter().find_map(|instr| match instr {
            Instr::While {
                live_vars,
                init_ids,
                ..
            } => {
                let names = live_vars.iter().map(|(name, _)| name.clone());
                Some(names.zip(init_ids.iter().copied()).collect())
            }
            Instr::FnDef { body, .. } => first(body),
            _ => None,
        })
    }
    let source = format!(
        "fn main() -> i64 {{ let c: i64 = 3; let mut y: i64 = c; let mut x: i64 = c; \
         let mut w: i64 = 0; {body} return x + y; }}"
    );
    let module = crate::parser::parse(&source).expect("parse");
    let ir = crate::eval::lower_to_ir(&module).expect("lower");
    first(&ir.instrs).expect("a loop")
}

fn id(starts: &[(String, ValueId)], name: &str) -> ValueId {
    starts
        .iter()
        .find(|(own, _)| own == name)
        .expect("carried")
        .1
}

/// `c` is the first value of `main`.
const C: ValueId = ValueId(0);

/// Every form that reads `c` in the loop gives `x` an id of its own.
#[test]
fn a_read_of_the_other_name_separates() {
    for read in [
        "w = w + c;",
        "w = w + ~c;",
        "w = w + -c;",
        "match w { q if c > 5 => { w = 9; } _ => { } }",
        "match w { q if q > 5 => { w = c; } _ => { } }",
        "let q: [i64; 2] = [1, c];",
        "let (q, r) = (1, c);",
        "if w > 1 { w = w + { let k = 1; k + c }; }",
        "while w < c { w = w + 1; }",
        "for q in 0..c { w = w + 1; }",
        "return c;",
    ] {
        let starts = starts(&format!("while w < 3 {{ w = w + 1; x = x + 1; {read} }}"));
        assert_ne!(id(&starts, "x"), C, "{read}");
    }
    let starts = starts("while w < c { w = w + 1; x = x + 1; }");
    assert_ne!(id(&starts, "x"), C, "the condition");
}

/// A loop that reads no other name, and one where only a region or an exit hands `x` on: the
/// canonical bytes stay as they were.
#[test]
fn no_read_keeps_the_id() {
    for body in [
        "x = x + 1;",
        "y = 1; x = 2;",
        "y = 1; if w > 9 { x = 7; }",
        "y = 1; match w { 9 => { x = 7; } _ => { } }",
        "y = 1; let mut v: i64 = 0; while v < 0 { v = v + 1; x = 7; }",
        "y = 1; if w == 2 { break; } x = 7;",
        "y = 1; if w == 2 { continue; } x = 7;",
    ] {
        let starts = starts(&format!("while w < 3 {{ w = w + 1; {body} }}"));
        assert_eq!(id(&starts, "x"), C, "{body}");
    }
}

/// The store of an element changes the array. `a` is the third value of `main`.
#[test]
fn an_element_store_separates_arrays() {
    let b = |body: &str| {
        let arrays = "let a: [i64; 2] = [3, 5]; let mut b: [i64; 2] = a;";
        id(
            &starts(&format!("{arrays} while w < 3 {{ w = w + 1; {body} }}")),
            "b",
        )
    };
    assert_eq!(b("b[0] = 4;"), ValueId(2));
    assert_ne!(b("b[0] = 4; w = w + a[1];"), ValueId(2));
    assert_ne!(b("b = [4, 4]; w = w + a[1];"), ValueId(2));
}

/// An inner variable with the name of an outer number is an array of its own.
#[test]
fn an_inner_array_does_not_make_the_outer_variable_an_array() {
    let source = "fn main() -> i64 { let c: i64 = 3; let mut x: i64 = c; let mut w: i64 = 0; \
         while w < 3 { w = w + 1; x = x + c; { let mut x: [i64; 2] = [1, 2]; x[0] = 3; } } \
         return x; }";
    let module = crate::parser::parse(source).expect("parse");
    let ir = crate::eval::lower_to_ir(&module).expect("lower");
    let body = ir.instrs.iter().find_map(|instr| match instr {
        Instr::FnDef { body, .. } => Some(body),
        _ => None,
    });
    let body = body.expect("a function");
    assert!(!body.iter().any(|i| matches!(i, Instr::ArrayLoad { .. })));
}
