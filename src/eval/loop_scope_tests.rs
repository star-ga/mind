// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a loop exit writes into the module.

use crate::ir::{Instr, ValueId};

type Live = Vec<(String, ValueId)>;

/// The variables of the first exit of `main`, and those of the first branch around it.
fn first_exit(body: &str) -> Live {
    fn find(instrs: &[Instr]) -> Option<Live> {
        instrs.iter().find_map(|instr| match instr {
            Instr::Break { live } | Instr::Continue { live } => Some(live.clone()),
            Instr::FnDef { body, .. } | Instr::While { body, .. } => find(body),
            Instr::If { then_instrs, .. } => find(then_instrs),
            _ => None,
        })
    }
    let source =
        format!("fn main() -> i64 {{ let mut x: i64 = 5; let mut w: i64 = 0; {body} return x; }}");
    let module = crate::parser::parse(&source).expect("parse");
    let ir = crate::eval::lower_to_ir(&module).expect("lower");
    find(&ir.instrs).expect("an exit")
}

/// The exit names what the program names, once and sorted, and a hidden variable by its value.
#[test]
fn an_exit_lists_each_name_once() {
    let hidden = first_exit(
        "while w < 3 { w = w + 1; if w > 9 { x = 1; } if w > 0 { let x: i64 = 7; break; } }",
    );
    let plain = first_exit(
        "while w < 3 { w = w + 1; if w > 9 { x = 1; } if w > 0 { let z: i64 = 7; break; } }",
    );
    let names = |live: &Live| {
        live.iter()
            .map(|(name, _)| name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(&hidden), ["w", "x"]);
    assert_eq!(names(&plain), ["w", "x", "z"]);
    assert_eq!(hidden[..], plain[..2]);
}

/// A variable that the loop does not carry leaves the bytes as they were.
#[test]
fn an_exit_of_a_loop_that_does_not_change_the_variable() {
    let kept = first_exit("while w < 3 { w = w + 1; if w > 0 { let x: i64 = 7; break; } }");
    let named = first_exit("while w < 3 { w = w + 1; if w > 0 { let z: i64 = 7; break; } }");
    assert_eq!(
        kept[1].1, named[2].1,
        "the exit holds the inner value, which the loop does not read"
    );
}

/// A store to an element changes the array, so the loop carries it.
#[test]
fn an_exit_holds_an_array_with_a_changed_element() {
    let body = |inner: &str| {
        first_exit(&format!(
            "let mut a: [i64; 2] = [1, 2]; while w < 3 {{ w = w + 1; a[0] = a[0] + 1; \
             if w > 0 {{ let {inner}: i64 = 7; break; }} }}"
        ))
    };
    let (hidden, plain) = (body("a"), body("z"));
    assert_eq!(hidden[0].0, "a");
    assert_eq!(hidden[..], plain[..3]);
}
