// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Each end of a value that goes into a sum whose payload no program wrote: `o = if c { Some(a) } else {
//! Some(b) };`. The `if` has one integer type, and the payload the one that holds the number of each end. So
//! a branch says its types when it is typed, for its names are out of scope behind it.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, HashMap};

use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::int_types::Typer;
use crate::eval::int_types::none_arm::join_payloads;
use crate::eval::int_types::ty::{Ty, generic, payload};

/// The ends that this pass over a body has seen.
#[derive(Default)]
pub(super) struct Ways {
    /// The type that holds the value of each branch, by the place of the `if` or the `match`.
    joined: HashMap<Span, Ty>,
    /// The type of the payload that stands at this place; `Ty::No`: nothing says it.
    payloads: BTreeMap<(usize, usize), Ty>,
}

impl Ways {
    pub(super) fn clear(&mut self) {
        self.joined.clear();
        self.payloads.clear();
    }

    /// The type of the payload `node`, when a value of a sum was asked for its ends.
    pub(super) fn payload(&self, node: &Node) -> Option<&Ty> {
        self.payloads.get(&(node.span().start(), node.span().end()))
    }
}

/// The name of a variant without its enum.
fn last_name(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// Which payload of a sum the variant `callee` holds.
pub(super) fn payload_of(callee: &str) -> Option<usize> {
    match last_name(callee) {
        "Some" | "Ok" => Some(0),
        "Err" => Some(1),
        _ => None,
    }
}

fn is_empty(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_empty(inner),
        Node::Lit(Literal::Ident(name), _) => last_name(name) == "None",
        _ => false,
    }
}

/// Is `node` no literal and no calculation? A number without a type is an `i64` there.
fn is_read(node: &Node) -> bool {
    matches!(
        node,
        Node::Lit(Literal::Ident(_), _)
            | Node::Call { .. }
            | Node::MethodCall { .. }
            | Node::FieldAccess { .. }
            | Node::IndexAccess { .. }
    )
}

impl Typer<'_> {
    /// A branch of the `if` or the `match` at `at` ends in `last`, of the type `ty`.
    pub(in crate::eval::int_types) fn note_way(&mut self, at: Span, last: Option<&Node>, ty: &Ty) {
        let (Some(last), Ty::Is(_)) = (last, ty) else {
            return;
        };
        let own = self.each_way(last, ty);
        let joined = match self.mixed.unheld.ways.joined.get(&at) {
            Some(before) => join_payloads(before, &own),
            None => own,
        };
        self.mixed.unheld.ways.joined.insert(at, joined);
    }

    /// The type `ty` of `value` with the integer types that hold the number of each end of it.
    pub(in crate::eval::int_types) fn each_way(&mut self, value: &Node, ty: &Ty) -> Ty {
        match value {
            Node::Paren(inner, _) => self.each_way(inner, ty),
            Node::Block { stmts, .. } => match stmts.last() {
                Some(last) => self.each_way(last, ty),
                None => ty.clone(),
            },
            Node::If { span, .. } | Node::Match { span, .. } => {
                let joined = self.mixed.unheld.ways.joined.get(span);
                joined.unwrap_or(ty).clone()
            }
            Node::Call { callee, args, .. } if ty.is_sum() && args.len() == 1 => {
                let (Some(at), Ty::Is(TypeAnn::Generic { name, args: parts })) =
                    (payload_of(callee), ty)
                else {
                    return ty.clone();
                };
                let mut parts = parts.clone();
                let own = self.payload_way(&args[0], &payload(ty, at));
                if let Some(part) = parts.get_mut(at) {
                    *part = own.ann();
                }
                generic(name, parts)
            }
            _ => ty.clone(),
        }
    }

    /// [`Self::each_way`] of a payload, or of a part of one that is a tuple. Its own type is kept.
    fn payload_way(&mut self, value: &Node, ty: &Ty) -> Ty {
        match (value, ty) {
            (Node::Paren(inner, _), _) => return self.payload_way(inner, ty),
            (Node::Tuple { elements, .. }, Ty::Is(TypeAnn::Tuple { elements: parts }))
                if elements.len() == parts.len() =>
            {
                let pairs = elements.iter().zip(parts);
                let own = pairs.map(|(value, ty)| self.payload_way(value, &Ty::of(ty)).ann());
                return Ty::Is(TypeAnn::Tuple {
                    elements: own.collect(),
                });
            }
            _ => {}
        }
        let own = match self.each_way(value, ty) {
            Ty::Lit if is_read(value) => Ty::Is(TypeAnn::ScalarI64),
            own => own,
        };
        if !is_empty(value) {
            let at = (value.span().start(), value.span().end());
            self.mixed.unheld.ways.payloads.insert(at, own.clone());
        }
        own
    }
}
