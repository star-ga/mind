// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `main` without a result type ends with the status 0. Where a way through its body ends in a
//! number or a `bool`, that value is lost, and the warning `value_change` stands at it. The value of a
//! `return` is the status in 0.10, and release 0.11 refuses it: it has that warning too.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::BTreeMap;

use super::super::provenance::{TailYield, tail_yield};
use super::addresses::known;
use super::kinds::kind_of;
use super::types::{Ty, is_float, is_handle};
use super::{Stores, canonical, check_stored};
use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn, ends_in_semicolon};
use crate::diagnostics::{LOST_STATUS, VALUE_CHANGE_CODE};
use crate::type_checker::nerve_walk;
use crate::type_checker::{enum_variants_of, scalar_class_of_ann, split_enum_variant_path};

/// Where the ways through a function end in an expression with no `;` behind it.
#[derive(Default)]
pub(super) struct Ends {
    /// Of the `main` without a result type.
    now: Vec<Span>,
    /// The value of each `return` of that `main`.
    returned: Vec<Span>,
    /// The functions without a written result that such an end calls, by their name.
    unwritten: BTreeMap<String, (FnDefData, Vec<Span>)>,
}

/// The ends of the `main` of `module`, when it has no result type.
pub(super) fn ends(module: &Module) -> Ends {
    let mut found = Ends::default();
    let function = |name: &str| {
        module.items.iter().find_map(|item| match item {
            Node::FnDef(def, span) if def.name == name && !def.is_test => Some((def, *span)),
            _ => None,
        })
    };
    let Some((main, at)) = function("main").filter(|(def, _)| gives_nothing(def)) else {
        return found;
    };
    for stmt in &main.body {
        returned(stmt, &mut found.returned);
    }
    let mut braces = module.spelling.semicolon_braces.clone();
    braces.sort_unstable_by_key(|brace| brace.end());
    let spans = |last: &[&Node]| last.iter().map(|node| node.span()).collect();
    let mut open = last_of(main, at, &braces);
    found.now = spans(&open);
    while let Some(node) = open.pop() {
        let Node::Call { callee, .. } = node else {
            continue;
        };
        let called = function(callee).filter(|(def, _)| def.ret_type.is_none());
        let Some((def, at)) = called.filter(|_| !found.unwritten.contains_key(callee)) else {
            continue;
        };
        let last = last_of(def, at, &braces);
        let known = ((**def).clone(), spans(&last));
        found.unwritten.insert(callee.clone(), known);
        open.extend(last);
    }
    found
}

/// The last expression of each way through the body of `def`, the function at `at`.
fn last_of<'a>(def: &'a FnDefData, at: Span, braces: &[Span]) -> Vec<&'a Node> {
    let mut found = Vec::new();
    way(&def.body, at, braces, &mut found);
    found
}

/// Add the value of each `return` of the function around `node` to `found`. A written 0 is the
/// status of a `main` without a result type, so it is none.
fn returned(node: &Node, found: &mut Vec<Span>) {
    match node {
        Node::FnDef(..) | Node::Closure(..) => return,
        Node::Return {
            value: Some(value), ..
        } if !is_zero(value) => found.push(value.span()),
        _ => {}
    }
    nerve_walk::for_each_child(node, &mut |child| returned(child, found));
}

fn is_zero(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_zero(inner),
        node => matches!(node, Node::Lit(Literal::Int(0), _)),
    }
}

/// Has `def` no result type, or the one of no value?
fn gives_nothing(def: &FnDefData) -> bool {
    match def.ret_type.as_ref().map(canonical) {
        None => true,
        Some(TypeAnn::Named(name)) => name == "unit",
        Some(TypeAnn::Tuple { elements }) => elements.is_empty(),
        Some(_) => false,
    }
}

/// Add the ends of the list `stmts` of the form at `form` to `found`.
fn way<'a>(stmts: &'a [Node], form: Span, braces: &[Span], found: &mut Vec<&'a Node>) {
    let Some(mut last) = stmts.last() else {
        return;
    };
    if ends_in_semicolon(braces, last, form) {
        return;
    }
    while let Node::Paren(inner, _) = last {
        last = inner;
    }
    match tail_yield(last) {
        TailYield::Branches(lists) => {
            for list in lists {
                way(list, last.span(), braces, found);
            }
        }
        // A written 0 is the status itself, so nothing is lost.
        TailYield::Itself if is_zero(last) => {}
        TailYield::Itself => found.push(last),
        TailYield::Nothing => {}
    }
}

impl Stores<'_> {
    /// Warn where `node`, a value of the type `found`, is a number that ends such a `main`.
    pub(super) fn lost_status(&mut self, node: &Node, found: &Ty) {
        let at = node.span();
        if !self.captured.ends.now.contains(&at) {
            return;
        }
        let Some(cast) = self.status_cast(node, found) else {
            return;
        };
        let message = format!(
            "{LOST_STATUS} and this value is lost: write `fn main() -> i64`{cast} for this status, or `;` \
             behind the value"
        );
        self.report(message, at, VALUE_CHANGE_CODE);
    }

    /// Warn where `value`, of the type `found`, is the one of a `return` in such a `main`.
    pub(super) fn given_status(&mut self, value: &Node, found: &Ty) {
        let at = value.span();
        if !self.captured.ends.returned.contains(&at) {
            return;
        }
        let address = known(found).is_some_and(|ty| kind_of(ty, self.fields).is_some());
        let form = match self.status_cast(value, found) {
            Some(cast) => cast,
            None if address => " and a number here",
            None => return,
        };
        let message = format!(
            "`fn main` has no result type, and this value is the status of the program: write \
             `fn main() -> i64`{form}; release 0.11 refuses it"
        );
        self.report(message, at, VALUE_CHANGE_CODE);
    }

    /// What a program writes at `node`, a number of the type `found`, to give it as the status, which
    /// is a whole number; `None` where it is no number.
    fn status_cast(&mut self, node: &Node, found: &Ty) -> Option<&'static str> {
        let float = match found {
            Ty::Int | Ty::High => false,
            Ty::Float => true,
            Ty::Is(ty) | Ty::Free(ty) if scalar_class_of_ann(ty).is_some() => is_float(ty),
            // A variant with a value is an address.
            found if self.is_plain_enum(node, found) => false,
            _ if self.calls_a_number(node) => false,
            _ => return None,
        };
        Some(if float { " and `(..) as i64` here" } else { "" })
    }

    /// Is `node`, a value of the type `found`, one of an enum without values, of this file or of
    /// another one? A written variant of another file has no type here, but names its enum.
    fn is_plain_enum(&self, node: &Node, found: &Ty) -> bool {
        let name = match (found, node) {
            (Ty::Is(TypeAnn::Named(name)), _) => name.clone(),
            (_, Node::Lit(Literal::Ident(path), _)) => match split_enum_variant_path(path) {
                Some((name, _)) => name,
                None => return false,
            },
            _ => return false,
        };
        if enum_variants_of(&name).is_some() {
            return !is_handle(&TypeAnn::Named(name), false, self.fields);
        }
        #[cfg(feature = "cross-module-imports")]
        return crate::qualified_enums::enum_here(&name).is_some_and(|(_, boxed)| !boxed);
        #[cfg(not(feature = "cross-module-imports"))]
        false
    }

    /// Is `node` a load, or a call of a function without a written result that ends in a number?
    fn calls_a_number(&mut self, node: &Node) -> bool {
        let Node::Call { callee, .. } = node else {
            return false;
        };
        if callee.starts_with("__mind_load_") {
            return true;
        }
        // Taken out while it is read: a function that calls itself ends the search.
        let Some((def, own)) = self.captured.ends.unwritten.remove(callee) else {
            return false;
        };
        let outer = std::mem::replace(&mut self.captured.ends.now, own);
        let (mut told, captured) = (Vec::new(), &mut *self.captured);
        check_stored(&def, self.fields, captured, self.src, self.file, &mut told);
        self.captured.ends.now = outer;
        told.iter().any(|one| one.message.starts_with(LOST_STATUS))
    }
}
