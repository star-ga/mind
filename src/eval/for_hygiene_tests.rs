// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which loops get a made name for their counter.

use crate::ir::{Instr, module_const_value};

/// The names that the first loop of `main` carries.
fn carried(source: &str) -> Vec<String> {
    fn first(instrs: &[Instr]) -> Option<Vec<String>> {
        instrs.iter().find_map(|instr| match instr {
            Instr::While { live_vars, .. } => {
                Some(live_vars.iter().map(|(name, _)| name.clone()).collect())
            }
            Instr::FnDef { body, .. } => first(body),
            Instr::If { then_instrs, .. } => first(then_instrs),
            _ => None,
        })
    }
    let module = crate::parser::parse(source).expect("parse");
    let ir = crate::eval::lower_to_ir(&module).expect("lower");
    first(&ir.instrs).expect("a loop")
}

fn is_made(source: &str) -> bool {
    let names = carried(source);
    assert_eq!(names.len(), 1, "{names:?}");
    names[0].starts_with("__for_i_")
}

#[test]
fn a_loop_over_the_name_of_a_constant_has_a_made_name() {
    let main = "fn main() -> i64 { for K in 0..3 { } return 0; }\n";
    assert!(is_made(&format!("const K: i64 = 7;\n{main}")));
    assert!(is_made(&format!("{main}const K: i64 = 7;\n")), "below");
    assert!(is_made(&format!("const K: [i64; 2] = [1, 2];\n{main}")));
    assert!(!is_made(&format!("const L: i64 = 7;\n{main}")));
    assert!(!is_made(main));
    assert!(is_made(&format!("enum E {{ J, K }}\n{main}")), "a variant");
    assert!(is_made(&format!("{main}enum E {{ J, K(i64) }}\n")), "below");
    assert!(!is_made(&format!("enum K {{ J, L }}\n{main}")));
}

/// A name that only the project table knows is not seen by the file; the end of the range that
/// reads the name of the loop is a reason of its own.
#[test]
fn the_project_table_alone_gives_no_made_name() {
    let seven = crate::ast::Node::Lit(crate::ast::Literal::Int(7), crate::ast::Span::new(0, 1));
    crate::ir::set_project_consts([("K".to_string(), seven)].into());
    let unseen = is_made("fn main() -> i64 { for K in 0..3 { } return 0; }");
    let known = module_const_value("K").is_some();
    let end = is_made("fn main() -> i64 { for K in 0..(K + 1) { } return 0; }");
    crate::ir::clear_project_consts();
    assert!(known, "the control: the table holds K");
    assert!(!unseen);
    assert!(end);
}

/// A binding in a nested block hides the counter only from a `continue` of this loop there.
#[test]
fn a_counter_hidden_at_a_continue_has_a_made_name() {
    let main = |body: &str| {
        is_made(&format!(
            "fn main() -> i64 {{ for i in 0..3 {{ {body} }} return 0; }}"
        ))
    };
    for (made, body) in [
        (true, "let i: i64 = 9;"),
        (true, "if i > 0 { let i: i64 = 9; continue; }"),
        (true, "if i > 0 { let (i, j) = (9, 1); continue; }"),
        (true, "match 1 { i => { continue; } }"),
        (false, "if i > 0 { let i: i64 = 9; }"),
        (false, "if i > 0 { let i: i64 = 9; break; }"),
        (false, "if i > 0 { let j: i64 = 9; continue; }"),
        (false, "while i > 5 { let i: i64 = 9; continue; }"),
        // The binding is not in scope at the `continue`.
        (false, "if i > 0 { let i: i64 = 9; } else { continue; }"),
        (false, "if i > 0 { continue; let i: i64 = 9; }"),
        (false, "if i > 0 { if i > 1 { let i: i64 = 9; } continue; }"),
        (
            false,
            "match i { 0 => { let i: i64 = 9; }, _ => { continue; } }",
        ),
        // It is, from a block or a branch inside its scope.
        (true, "if i > 0 { let i: i64 = 9; if i > 1 { continue; } }"),
        (true, "if i > 0 { let i: i64 = 9; { continue; } }"),
    ] {
        assert_eq!(main(body), made, "{body}");
    }
}

/// A loop reads values of the enclosing stream that none of its own operands name: the
/// end of its range, when the counter has a made name. Dead code removal keeps them.
#[test]
fn the_end_of_a_range_with_a_made_counter_survives_pruning() {
    for body in [
        "for i in 0..3 { x = x + 1 }",
        "for k in 0..3 { x = x + 1; k = k + 1 }",
    ] {
        let source = format!("let i = 7;\nlet mut x = i;\n{body};\nx");
        let compiled = crate::compile_source(&source, &Default::default());
        assert!(compiled.is_ok(), "{source}: {:?}", compiled.err());
    }
}
