// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module `let`s that a function makes its own.
//!
//! A function takes no value of the module. When it assigns a `let` of a module around it on
//! every path before it reads it, the name is a local of the function: a `let` of that name is
//! put in front of the body, so each route sees a local. Its value is never read. Every other
//! function stays as it is, and the name pass of the checker refuses it (E2002).
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::{BTreeMap, BTreeSet};

use super::Enums;
use crate::ast::{FnDefData, Literal, MatchArm, Node, Pattern, TypeAnn};
use crate::eval::closures::node_children_ref;

mod certain;

/// The name of a module `let` and the statement that a function gets for it.
type Lets = BTreeMap<String, Node>;

/// The functions of `items`, with the lets around them.
pub(super) fn own(items: &mut [Node], outer: &Lets, enums: &Enums<'_, '_>, src: &str) {
    let mut lets = outer.clone();
    let (mut here, mut hidden) = (BTreeSet::new(), BTreeSet::new());
    for item in items.iter() {
        match item {
            Node::Let {
                name,
                ann,
                value,
                span,
                ..
            } => {
                // Two lets of one name at one level: the name stays as it is.
                if !here.insert(name) {
                    hidden.insert(name);
                }
                let value = if enums.constant(value) {
                    value.clone()
                } else {
                    Box::new(Node::Lit(zero(ann.as_ref()), *span))
                };
                let front = Node::Let {
                    name: name.clone(),
                    mutable: true,
                    ann: ann.clone(),
                    value,
                    span: *span,
                };
                lets.insert(name.clone(), front);
            }
            Node::LetTuple { names, .. } => hidden.extend(names),
            Node::Const { name, .. } | Node::ExternConst { name, .. } => {
                hidden.insert(name);
            }
            Node::FnDef(function, _) => {
                hidden.insert(&function.name);
            }
            Node::ExternBlock { fns, .. } => hidden.extend(fns.iter().map(|f| &f.name)),
            _ => {}
        }
    }
    lets.retain(|name, _| !hidden.contains(name));
    for item in items {
        match item {
            Node::Block { stmts, .. } => own(stmts, &lets, enums, src),
            Node::FnDef(function, _) => function_owns(function, &lets, enums, src),
            Node::ImplBlock { methods, .. } => {
                for method in methods {
                    if let Node::FnDef(function, _) = method {
                        function_owns(function, &lets, enums, src);
                    }
                }
            }
            _ => {}
        }
    }
}

/// The value of a let whose own value is not copied.
fn zero(ann: Option<&TypeAnn>) -> Literal {
    match ann {
        Some(TypeAnn::ScalarF32 | TypeAnn::ScalarF64) => Literal::Float(0.0),
        _ => Literal::Int(0),
    }
}

fn function_owns(function: &mut FnDefData, lets: &Lets, enums: &Enums<'_, '_>, src: &str) {
    let params: Vec<&str> = function.params.iter().map(|p| p.name.as_str()).collect();
    let body = &function.body;
    let covers = |arms: &[_]| enums.covers(arms, src);
    let front: Vec<Node> = lets
        .iter()
        .filter(|(name, _)| certain::owns(body, &params, name, &covers))
        .map(|(_, front)| front.clone())
        .collect();
    function.body.splice(0..0, front);
}

impl Enums<'_, '_> {
    /// Is it sure that one arm of a `match` runs? An arm takes every value, the arms are `true`
    /// and `false`, or they name every variant of one enum. The check does not refuse each
    /// match that leaves a variant out, so the variants are counted here.
    fn covers(&self, arms: &[MatchArm], src: &str) -> bool {
        let (mut bare, mut paths) = (BTreeSet::new(), BTreeSet::new());
        let mut bools = [false; 2];
        for arm in arms.iter().filter(|arm| arm.guard.is_none()) {
            match &arm.pattern {
                Pattern::Wildcard => return true,
                Pattern::Ident(name) if !self.names.contains(name) => return true,
                Pattern::Ident(name) => {
                    bare.insert(name.as_str());
                }
                Pattern::EnumVariant { path, args } if args.iter().all(|a| self.takes_all(a)) => {
                    match self.split(path) {
                        Some((owner, variant, _)) => _ = paths.insert((owner, variant)),
                        None => _ = bare.insert(path.as_str()),
                    }
                }
                Pattern::EnumStruct { path, fields }
                    if fields.iter().all(|(_, part)| self.takes_all(part)) =>
                {
                    paths.extend(self.split(path).map(|(o, v, _)| (o, v)));
                }
                Pattern::Literal(Literal::Int(value @ (0 | 1))) => {
                    let word = ["false", "true"][*value as usize];
                    bools[*value as usize] |= src[arm.span.start()..].starts_with(word);
                }
                _ => {}
            }
        }
        bools == [true; 2]
            || self.owners.iter().any(|(owner, all)| {
                let names = |v: &String| {
                    bare.contains(v.as_str()) || paths.contains(&(owner.clone(), v.clone()))
                };
                matches!(all, Some(all) if !all.is_empty() && all.keys().all(names))
            })
    }

    /// Does this part of a pattern take every value?
    fn takes_all(&self, part: &Pattern) -> bool {
        match part {
            Pattern::Wildcard => true,
            Pattern::Ident(name) => !self.names.contains(name),
            Pattern::Tuple(parts) => parts.iter().all(|p| self.takes_all(p)),
            _ => false,
        }
    }

    /// Is `value` made only of literals, records, lists, tuples, negation and variants?
    fn constant(&self, value: &Node) -> bool {
        match value {
            Node::Lit(Literal::Ident(name), _) => self.is_variant(name),
            Node::Lit(..) => true,
            Node::FieldAccess {
                receiver, field, ..
            } => matches!(&**receiver, Node::Lit(Literal::Ident(owner), _)
                if self.is_variant(&format!("{owner}::{field}"))),
            Node::Call { callee, .. } if !self.is_variant(callee) => false,
            Node::Call { .. }
            | Node::StructLit { .. }
            | Node::ArrayLit { .. }
            | Node::Tuple { .. }
            | Node::Neg { .. }
            | Node::Paren(..) => node_children_ref(value)
                .into_iter()
                .all(|part| self.constant(part)),
            _ => false,
        }
    }
}
