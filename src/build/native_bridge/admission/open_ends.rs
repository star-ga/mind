// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `fn f(n: i64) -> i64 { if n > 5 { return 9; } let b = n; }` for the admission of the native
//! lane, as the native compiler reads it (examples/mindc_mind/nb_open_end.mind): each end without a
//! value is written as the 0 that it gives, so the fence and the lowering judge a function that
//! gives a value everywhere. A result that is no number keeps its open end, and the fence names it.
//!
//! `fn v(k: i64) { if k > 5 { return 9; } }` has no result type. Where a line reads its value it is
//! an i64 function (examples/mindc_mind/nb_open_way.mind), and it gets that type here.

use std::collections::BTreeSet;

use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::closures::{node_children_mut, node_children_ref};
use crate::eval::lower::collection_result::value_reads;
use crate::type_checker::local_qualifier::{close_open_ends, functions_that_give};

pub(in crate::build::native_bridge) fn write_out(module: &mut Module) {
    type_the_read(module);
    // The ends that are a statement: the rule of the MLIR route, which writes `return;` there.
    if let Some(closed) = close_open_ends(module, false) {
        *module = closed;
    }
    for item in &mut module.items {
        let Node::FnDef(def, at) = item else { continue };
        let Some(zero) = zero(def.ret_type.as_ref()) else {
            continue;
        };
        close(&mut def.body, &zero, Span::new(at.end(), at.end()));
        def.body.iter_mut().for_each(|node| returns(node, &zero));
    }
}

/// Give each function without a result type whose value is read the type i64.
fn type_the_read(module: &mut Module) {
    let defs = || {
        module.items.iter().filter_map(|item| match item {
            Node::FnDef(def, _) => Some(def),
            _ => None,
        })
    };
    let bare: BTreeSet<String> = defs()
        .filter(|def| def.ret_type.is_none() && def.name != "main")
        .map(|def| def.name.clone())
        .collect();
    if bare.is_empty() {
        return;
    }
    let reads = value_reads(module, BTreeSet::new(), bare.clone(), &|_, _, _| false).1;
    let mut read: BTreeSet<String> = reads.into_iter().map(|(name, _)| name).collect();
    // One that says `return 9;` is an i64 function too, also where no line reads it.
    let gives = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
    let giving = defs().filter(|def| def.body.iter().any(|node| any(node, &gives)));
    read.extend(giving.map(|def| def.name.clone()));
    // The value of a function with a result, or of a read one, is that of the call it ends in,
    // where that one gives a value: behind another call the end is open.
    let gives = functions_that_give(module);
    loop {
        let mut calls = BTreeSet::new();
        for def in defs().filter(|def| def.ret_type.is_some() || read.contains(&def.name)) {
            given_by_list(&def.body, &mut calls);
            def.body.iter().for_each(|node| returned(node, &mut calls));
        }
        let known = read.len();
        read.extend(calls.into_iter().filter(|name| gives.contains(name)));
        if read.len() == known {
            break;
        }
    }
    for item in &mut module.items {
        if let Node::FnDef(def, _) = item
            && def.ret_type.is_none()
            && read.contains(&def.name)
        {
            def.ret_type = Some(TypeAnn::ScalarI64);
        }
    }
}

fn any(node: &Node, holds: &dyn Fn(&Node) -> bool) -> bool {
    let mut parts = node_children_ref(node).into_iter();
    holds(node) || parts.any(|part| any(part, holds))
}

/// The calls that give the value of a list.
fn given_by_list(stmts: &[Node], calls: &mut BTreeSet<String>) {
    if let Some(last) = stmts.last() {
        given_by(last, calls);
    }
}

fn given_by(node: &Node, calls: &mut BTreeSet<String>) {
    match node {
        Node::Call { callee, .. } => {
            calls.insert(callee.clone());
        }
        Node::Paren(inner, _) => given_by(inner, calls),
        Node::Block { stmts, .. } => given_by_list(stmts, calls),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            given_by_list(then_branch, calls);
            given_by_list(else_branch.as_deref().unwrap_or_default(), calls);
        }
        Node::Match { arms, .. } => arms.iter().for_each(|arm| given_by(&arm.body, calls)),
        _ => {}
    }
}

/// The calls that a `return` below `node` gives.
fn returned(node: &Node, calls: &mut BTreeSet<String>) {
    if let Node::Return {
        value: Some(value), ..
    } = node
    {
        given_by(value, calls);
    }
    let parts = node_children_ref(node).into_iter();
    parts.for_each(|part| returned(part, calls));
}

fn zero(result: Option<&TypeAnn>) -> Option<Literal> {
    match result? {
        TypeAnn::ScalarI64 | TypeAnn::ScalarBool => Some(Literal::Int(0)),
        TypeAnn::ScalarF64 => Some(Literal::Float(0.0)),
        _ => None,
    }
}

/// `zero` stands in an empty list and behind a loop at the end of `stmts`, also one that only a
/// `return` leaves. An `if` without `else` there gets one that gives `zero`.
fn close(stmts: &mut Vec<Node>, zero: &Literal, at: Span) {
    match stmts.last_mut() {
        None => stmts.push(Node::Lit(zero.clone(), at)),
        Some(last @ Node::While { .. }) => {
            let end = Span::new(last.span().end(), last.span().end());
            stmts.push(Node::Lit(zero.clone(), end));
        }
        Some(last) => close_form(last, zero),
    }
}

fn close_form(node: &mut Node, zero: &Literal) {
    match node {
        Node::Paren(inner, _) => close_form(inner, zero),
        Node::Block { stmts, span } => close(stmts, zero, Span::new(span.end(), span.end())),
        Node::Match { arms, .. } => {
            (arms.iter_mut()).for_each(|arm| close_form(&mut arm.body, zero));
        }
        Node::If {
            then_branch,
            else_branch,
            span,
            ..
        } => {
            let end = Span::new(span.end(), span.end());
            close(then_branch, zero, end);
            close(else_branch.get_or_insert_default(), zero, end);
        }
        _ => {}
    }
}

/// `return;` gives `zero`. A closure has its own result.
fn returns(node: &mut Node, zero: &Literal) {
    match node {
        Node::Closure(..) | Node::FnDef(..) => return,
        Node::Return { value, span } if value.is_none() => {
            let end = Span::new(span.end(), span.end());
            *value = Some(Box::new(Node::Lit(zero.clone(), end)));
        }
        _ => {}
    }
    let parts = node_children_mut(node).into_iter();
    parts.for_each(|part| returns(part, zero));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::native_lane_profile::profile_lane_admits_source;

    fn admits(text: &str, written: bool) -> Result<(), &'static str> {
        let mut ast = crate::parser::parse(text).expect("a program");
        if written {
            write_out(&mut ast);
        }
        profile_lane_admits_source(&ast, true).map_err(|r| r.construct)
    }

    fn function(result: &str, body: &str) -> String {
        format!(
            "fn u(k: i64) {{ let b = k; }}\nfn f(n: i64) -> {result} {{ {body} }}\n\
             fn main() -> i64 {{ let r = f(3); return 0; }}"
        )
    }

    #[test]
    fn each_open_end_of_a_number_is_a_zero() {
        for (result, body) in [
            ("i64", "if n > 5 { return 9; } let b = n;"),
            ("i64", "if n > 5 { 9 }"),
            ("i64", "if n > 5 { if n > 8 { 9 } } else { 7 }"),
            ("i64", "if n > 5 { 9 } else if n > 4 { 8 }"),
            ("i64", "if n > 5 { return 9; } u(n);"),
            ("i64", "if n > 5 { return; } return 3;"),
            (
                "i64",
                "let mut s = n; while s > 0 { s = s - 1; if s > 7 { return s; } }",
            ),
            ("i64", "if n > 5 { 9 } else { if n > 4 { 8 } }"),
            ("i64", "if n > 5 { 9 } else { }"),
            ("i64", "if n > 5 { } else { 9 }"),
            (
                "i64",
                "let mut s = n; loop { s = s + 1; if s > 11 { return s; } }",
            ),
            ("bool", "if n > 5 { return true; } let b = n;"),
            ("f64", "if n > 5 { return 9.5; } let b = n;"),
            ("f64", "if n > 5 { 9.5 }"),
            ("f64", "if n > 5 { return 9.5; } u(n);"),
            ("bool", "if n > 5 { return true; } u(n);"),
            ("f64", "if n > 5 { return; } return 2.5;"),
        ] {
            let text = function(result, body);
            assert_eq!(admits(&text, false), Err("lane.type.mismatch"), "{body}");
            assert_eq!(admits(&text, true), Ok(()), "{result}: {body}");
        }
    }

    /// A made zero stands at no text: the check of float literals reads the text at each one.
    #[test]
    fn a_name_with_a_line_and_an_e_is_no_number() {
        for body in [
            "if n > 5 { return 9.5; } let my_e: i64 = n;",
            "if n > 5 { return 9.5; } my_e(n);",
            "if n > 5 { return 9.5; } else { // my_e\n }",
            "if n > 5 { return 9.5; } while n < 9 { let my_e = n; }",
            "if n > 5 { return; } // my_e\n return 9.5;",
            "",
        ] {
            let text =
                format!("fn my_e(k: i64) {{ let b = k; }}\nfn f_e(n: i64) -> f64 {{ {body} }}");
            let mut ast = crate::parser::parse(&text).expect("a program");
            write_out(&mut ast);
            let origins = [("t.mind".to_string(), 0)];
            let judged =
                crate::build::native_bridge::float_separator::refuse(&ast, &text, &origins);
            assert_eq!(judged, Ok(()), "{body}");
        }
    }

    #[test]
    fn a_value_of_another_type_is_still_named() {
        for (result, body) in [
            ("i64", "if n > 5 { 9.5 }"),
            ("i64", "if n > 5 { return 9.5; } let b = n;"),
            ("f64", "if n > 5 { 9 }"),
            ("P", "if n > 5 { return P { a: n }; } let b = n;"),
            ("P", "if n > 5 { P { a: n } }"),
        ] {
            let text = format!("struct P {{ a: i64 }}\n{}", function(result, body));
            assert!(admits(&text, true).is_err(), "{result}: {body}");
        }
    }

    #[test]
    fn a_function_without_a_result_type_is_an_i64_one_where_its_value_is_read() {
        let v = "fn v(k: i64) { if k > 5 { return 9; } let b = k; }";
        for (first, body) in [
            (v, "let y = v(n) * 2; return y;"),
            (v, "if n > 8 { return 4; } v(n)"),
            (v, "return v(n);"),
            (v, "v(n); return n;"),
            (v, "if n > 4 { v(n) } else { 2 }"),
            ("fn v(k: i64) { let b = k; }", "v(n)"),
            ("fn v(k: i64) { k + 5 }", "return v(n);"),
            (
                "fn x(k: i64) { if k > 6 { 3 } }\nfn v(k: i64) { x(k) }",
                "v(n)",
            ),
        ] {
            let text = format!("{first}\n{}", function("i64", body));
            assert_eq!(admits(&text, false), Err("lane.type.mismatch"), "{body}");
            assert_eq!(admits(&text, true), Ok(()), "{first} {body}");
        }
        let text = format!("fn v() {{ 2.5 }}\n{}", function("i64", "v(); return n;"));
        assert_eq!(
            admits(&text, true),
            admits(&text, false),
            "nothing reads the value"
        );
        let text = format!("fn v() {{ 2.5 }}\n{}", function("i64", "return v();"));
        assert_eq!(admits(&text, true), Err("lane.type.mismatch"));
    }

    #[test]
    fn a_function_that_gives_a_value_everywhere_keeps_its_tree() {
        let text = function("i64", "if n > 5 { return 9; } else { return n; }");
        let mut ast = crate::parser::parse(&text).expect("a program");
        let before = format!("{:?}", ast.items);
        write_out(&mut ast);
        assert_eq!(format!("{:?}", ast.items), before);
    }
}
