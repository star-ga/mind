// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the `let` of a name says for as long as the name lives: the number of one that never changes, for
//! a cast to an enum and a place of one, and the function of std that gives a truth value as 1 or 0.

use std::collections::{BTreeMap, BTreeSet};

use super::super::facts::{Decls, Env, site};
use crate::ast::{Literal, Module, Node};
use crate::opt::fold::const_int;
use crate::type_checker::nerve_walk;

/// The functions of std that answer yes or no. They are declared `-> i64` and give 1 or 0.
const ANSWERS: [&str; 6] = [
    "string_eq",
    "string_contains",
    "string_starts_with",
    "string_validate_utf8",
    "map_contains_key",
    "map_contains_key_str",
];

/// Both by the place of the name in its `let`.
#[derive(Default)]
pub(in super::super) struct Fixed {
    pub(in super::super) numbers: BTreeMap<usize, i64>,
    answers: BTreeMap<usize, String>,
}

/// The name of the function or the method that `node` calls, when std has one that answers yes or no.
fn answer(node: &Node) -> Option<&str> {
    let of_method = |method: &&str| {
        let mut all = ANSWERS.iter().filter_map(|of| of.split_once('_'));
        all.any(|(_, name)| name == *method)
    };
    match node {
        Node::Paren(inner, _) => answer(inner),
        Node::Call { callee, .. } => {
            let name = callee.rsplit('.').next().unwrap_or(callee);
            Some(name).filter(|name| ANSWERS.contains(name))
        }
        Node::MethodCall { method, .. } => Some(method.as_str()).filter(of_method),
        _ => None,
    }
}

/// The number of each `let` without `mut` that is made of a literal, and the answer of std that a
/// `let` keeps. A name that the module assigns too, in whatever scope, has no number.
pub(in super::super) fn of(module: &Module) -> Fixed {
    let (mut found, mut assigned) = (Vec::new(), BTreeSet::new());
    let mut answers = BTreeMap::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::Let {
                name,
                mutable,
                ann,
                value,
                ..
            } => {
                let number = const_int(value).filter(|_| !mutable);
                found.extend(number.map(|n| (name, n)));
                let answer = answer(value).filter(|_| ann.is_none());
                answers.extend(answer.map(|of| (site(name), of.to_string())));
            }
            Node::Assign { name, .. } => _ = assigned.insert(name),
            _ => {}
        });
    }
    found.retain(|(name, _)| !assigned.contains(name));
    let numbers = found.into_iter().map(|(name, n)| (site(name), n));
    let numbers = numbers.collect();
    Fixed { numbers, answers }
}

impl Decls {
    /// Is `node` a truth value that std gives as 1 or 0, or the name of one? A function of the program
    /// with that name says itself what it gives.
    pub(in super::super) fn is_answer(&self, node: &Node, env: &Env) -> bool {
        let name = match node {
            Node::Paren(inner, _) => return self.is_answer(inner, env),
            Node::Lit(Literal::Ident(name), _) => {
                let place = env.get(name).and_then(|bound| bound.site);
                place.and_then(|(at, _)| self.fixed.answers.get(&at).map(String::as_str))
            }
            _ => answer(node),
        };
        let Some(name) = name else { return false };
        let own = |function: &String| {
            let before = function.strip_suffix(name);
            before.is_some_and(|before| before.is_empty() || before.ends_with('_'))
        };
        !self.params.keys().any(own) && !self.project_fns.keys().any(own)
    }
}
