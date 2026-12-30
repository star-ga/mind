// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a part of the source reads. A followed record keeps their types for a later look
//! at its fields, and an arm or the body of a loop starts with them. None of these takes the whole
//! scope: a function with many names and many such places would copy each name for each place.

use std::collections::BTreeMap;
use std::rc::Rc;

use crate::ast::{Literal, Node};
use crate::type_checker::nerve_walk;

use super::super::super::facts::{Bound, Env, Fact};
use super::Scope;

/// Give `keep` each name that stands in `node` and may be one of a scope.
fn each_name(node: &Node, keep: &mut impl FnMut(&str)) {
    nerve_walk::walk(node, &mut |node| match node {
        Node::Lit(Literal::Ident(name), _) | Node::Assign { name, .. } => keep(name),
        Node::Call { callee, .. } => keep(callee),
        Node::Closure(closure, _) => closure.captures.iter().for_each(|name| keep(name)),
        _ => {}
    });
}

/// The types of the names of `scope` that stand in `literal`.
pub(super) fn read_names(literal: &Node, scope: &Scope<'_>) -> Env {
    let bound = |fact: &Fact| Bound {
        fact: fact.clone(),
        site: None,
        shape: None,
    };
    let mut names = BTreeMap::new();
    each_name(literal, &mut |name| {
        if let Some((_, fact)) = scope.get(name) {
            names.insert(name.to_string(), bound(fact));
        }
    });
    Rc::new(names)
}

/// A scope of its own for `body`: the names of `scope` that stand in it.
pub(super) fn part<'a>(body: &[Node], scope: &Scope<'a>) -> Scope<'a> {
    let mut inner = Scope::new();
    for line in body {
        each_name(line, &mut |name| {
            if let Some((name, value)) = scope.get_key_value(name) {
                inner.entry(name).or_insert_with(|| value.clone());
            }
        });
    }
    inner
}

#[cfg(test)]
mod tests {
    use super::super::OPEN;
    use super::*;

    /// The names that the table of the literal in `let r = <literal>;` holds, beside 1,000 others.
    fn kept(literal: &str) -> Vec<String> {
        let names: Vec<String> = (0..1000).map(|at| format!("n{at}")).collect();
        let own = ["a", "f", "b"].into_iter();
        let scope: Scope<'_> = (names.iter().map(String::as_str).chain(own))
            .map(|name| (name, OPEN))
            .collect();
        let module = crate::parser::parse(&format!("let r = {literal};\n")).expect("it parses");
        let Some(Node::Let { value, .. }) = module.items.first() else {
            panic!("a let: {:?}", module.items);
        };
        let kept: Vec<String> = read_names(value, &scope).keys().cloned().collect();
        let inner = part(std::slice::from_ref(value), &scope);
        assert!(inner.keys().eq(&kept), "{:?} and {kept:?}", inner.keys());
        kept
    }

    #[test]
    fn a_literal_keeps_the_names_that_it_reads_and_no_other() {
        assert_eq!(kept("P { x: 1, y: 2 }"), Vec::<String>::new());
        assert_eq!(kept("P { x: a, y: other }"), ["a"]);
        assert_eq!(
            kept("P { x: f(n7 + 1), y: Q { z: [b.c, 2] } }"),
            ["b", "f", "n7"]
        );
        assert_eq!(kept("P { x: (a, b).0, y: a.len() }"), ["a", "b"]);
    }
}
