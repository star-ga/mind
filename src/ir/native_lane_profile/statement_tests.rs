// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Statements that give no value, in the source walk and in the IR walk of the lane.

use super::*;

fn verdict(source: &str) -> Result<(), &'static str> {
    let ast = crate::parser::parse(source).expect(source);
    profile_lane_admits_source(&ast, true).map_err(|r| r.construct)?;
    let ir = crate::eval::lower_to_ir(&ast).expect(source);
    profile_lane_admits(&ast, &ir, true).map_err(|r| r.construct)
}

fn body(text: &str) -> Result<(), &'static str> {
    verdict(&format!(
        "fn main() -> i64 {{ let mut b = 1.0; let d = 4.0; let mut n = 0; {text} return n; }}"
    ))
}

#[test]
fn an_if_whose_branches_write_names_of_two_types_has_no_value() {
    for text in [
        "if n < 1 { b = d; }",
        "if n < 1 { n = 2; b = d; }",
        "if n < 1 { } else { b = d; }",
        "if n < 1 { b = d; } else { n = 1; }",
        "if n < 1 { n = 1; } else { if n < 2 { b = d; } else { b = d + 1.0; } }",
        "while n < 3 { n = n + 1; if n > 1 { b = d; } }",
    ] {
        assert_eq!(body(text), Ok(()), "{text}");
    }
    let last = "fn f(c: i64, d: f64) { let mut b = 1.0; if c > 0 { b = d; } }\n\
                fn main() -> i64 { f(1, 2.0); return 0; }";
    assert_eq!(verdict(last), Ok(()));
}

#[test]
fn two_values_of_two_types_are_still_refused() {
    for (text, key) in [
        ("if n < 1 { 1 } else { 2.0 }", "lane.type.branch_mismatch"),
        ("if n < 1 { d } else { n }", "lane.type.branch_mismatch"),
        (
            "n = if n < 1 { 1 } else { d };",
            "lane.type.branch_mismatch",
        ),
        ("if n < 1 { b = n; }", "lane.type.mismatch"),
        ("if n < 1 { n = d; }", "lane.type.mismatch"),
    ] {
        assert_eq!(body(text), Err(key), "{text}");
    }
}

/// The value of such an `if` has no type, so a read of it in the IR is refused.
#[test]
fn the_ir_walk_refuses_a_read_of_an_if_with_no_value() {
    let source =
        "fn main() -> i64 { let mut b = 1.0; let d = 4.0; if d > 2.0 { b = d; } return 0; }";
    let ast = crate::parser::parse(source).expect(source);
    let mut ir = crate::eval::lower_to_ir(&ast).expect(source);
    assert_eq!(profile_lane_admits(&ast, &ir, true), Ok(()));
    let mut reads = 0;
    for instr in &mut ir.instrs {
        let Instr::FnDef { body, .. } = instr else {
            continue;
        };
        let of_if = body.iter().find_map(|i| match i {
            Instr::If { dst, .. } => Some(*dst),
            _ => None,
        });
        for i in body.iter_mut() {
            if let Instr::Return { value } = i {
                *value = of_if;
                reads += 1;
            }
        }
    }
    assert_eq!(reads, 1);
    let got = profile_lane_admits(&ast, &ir, true).map_err(|r| r.construct);
    assert_eq!(got, Err("lane.type.mismatch"));
}
