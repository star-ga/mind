// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let (a, b) = (x, y);` for the admission of the native lane, as the native compiler reads it
//! (parse_let_tuple in examples/mindc_mind/nb_parse_let.mind): a `let` of a hidden name for each
//! element, from left to right, then a `let` for each name. So each value is there before a name
//! binds. A tuple `let` of another form, such as one of a call, stays, and the lane fence names it.

use crate::ast::{Literal, Module, Node};
use crate::eval::closures::node_children_mut;

pub(in crate::build::native_bridge) fn write_out(module: &mut Module) {
    module.items.iter_mut().for_each(walk);
}

fn walk(node: &mut Node) {
    match node {
        Node::FnDef(f, _) => {
            flat(&mut f.body);
            f.body.iter_mut().for_each(walk);
        }
        Node::Block { stmts: body, .. }
        | Node::While { body, .. }
        | Node::For { body, .. }
        | Node::ForEach { body, .. } => flat(body),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            flat(then_branch);
            else_branch.iter_mut().for_each(flat);
        }
        _ => {}
    }
    node_children_mut(node).into_iter().for_each(walk);
}

fn flat(body: &mut Vec<Node>) {
    let bind = |name: String, mutable: bool, value: Node| Node::Let {
        name,
        mutable,
        ann: None,
        span: value.span(),
        value: Box::new(value),
    };
    for mut node in std::mem::take(body) {
        let (elements, names, mutable) = match &mut node {
            Node::LetTuple {
                names,
                value,
                mutable,
                ..
            } => match &mut **value {
                Node::Tuple { elements, .. } if elements.len() == names.len() => {
                    (std::mem::take(elements), std::mem::take(names), *mutable)
                }
                _ => Default::default(),
            },
            _ => Default::default(),
        };
        if names.is_empty() {
            body.push(node);
            continue;
        }
        // No name of a program starts with a `(`, and the place of the element is its own.
        let at: Vec<_> = elements.iter().map(Node::span).collect();
        let hidden = |i: usize| format!("({}", at[i].start());
        for (i, element) in elements.into_iter().enumerate() {
            body.push(bind(hidden(i), false, element));
        }
        for (i, name) in names.into_iter().enumerate() {
            let value = Node::Lit(Literal::Ident(hidden(i)), at[i]);
            body.push(bind(name, mutable, value));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::native_lane_profile::profile_lane_admits_source;

    fn left(body: &str) -> (usize, Result<(), &'static str>) {
        let text = format!(
            "fn pair() -> (i64, i64) {{ return (1, 2); }}\nfn main() -> i64 {{ {body} return 0; }}"
        );
        let mut ast = crate::parser::parse(&text).expect("a program");
        write_out(&mut ast);
        let main = ast.items.remove(1);
        let mut tuples = 0;
        crate::type_checker::nerve_walk::walk(&main, &mut |node| {
            tuples += usize::from(matches!(node, Node::LetTuple { .. }));
        });
        ast.items = vec![main];
        (
            tuples,
            profile_lane_admits_source(&ast, true).map_err(|r| r.construct),
        )
    }

    #[test]
    fn a_tuple_let_is_one_let_for_each_name_in_each_block() {
        for body in [
            "let (a, b) = (1, 2);",
            "let a = 1.5; let (a, b) = (a * 2.0, a); let c = a + b;",
            "let mut (a, b) = (1, 2); a = b;",
            "while 1 < 0 { let (a, b) = (1, 2.5); }",
            "for i in 0..3 { if i > 1 { let (a, b) = (i, 2); } else { let (c, d) = (1, i); } }",
        ] {
            assert_eq!(left(body), (0, Ok(())), "{body}");
        }
    }

    #[test]
    fn another_form_stays_for_the_fence() {
        for body in ["let (a, b) = pair();", "let (a, b) = ((1, 2));"] {
            assert_eq!(left(body), (1, Err("lane.source.tuple")), "{body}");
        }
    }
}
