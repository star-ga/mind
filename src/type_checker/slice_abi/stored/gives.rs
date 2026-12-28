// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A text, a record or a collection that a map or a set gives is no number.
//!
//! Such a value is the address of a record. In a place of a number, beside a number and as a
//! condition it would be read as a number that no line of the program gives, and that changes
//! with each run. A function of std that takes any value in an `i64` still takes it, and
//! `(..) as i64` writes the address.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::keyed::Class;
use super::types::{Ty, integer, is_float};
use super::{ELEMENT, Stores, Want};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::doc::render_type;
use crate::eval::lower::map_methods::keyed;
use crate::type_checker::TYPE_ERR_CODE;

impl Stores<'_> {
    /// Does a method of a map or a set give the value of `node`, or an element of what it gives?
    pub(super) fn of_map(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.of_map(inner),
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| b.of_map),
            Node::MethodCall {
                receiver,
                method,
                span,
                ..
            } => self.given.contains(span) || method == "get" && self.of_map(receiver),
            Node::IndexAccess { receiver, .. } => self.of_map(receiver),
            _ => false,
        }
    }

    /// The written type of such a value, where it is an address.
    fn address(&self, node: &Node, found: &Ty) -> Option<String> {
        let (Ty::Is(ty) | Ty::Free(ty)) = found else {
            return None;
        };
        let address = matches!(
            self.class(ty),
            Some(Class::Text | Class::Record | Class::List(..))
        );
        (address && self.of_map(node)).then(|| render_type(ty))
    }

    fn report_address(&mut self, from: &str, at: Span, place: &str) {
        let text = format!(
            "{place} takes a number, and the map gives a value of type `{from}` here: declare the \
             place as `{from}`; for the value of one key write `m.get(k)`, before a `remove`"
        );
        self.report(text, at, TYPE_ERR_CODE);
    }

    /// Report such a value in the place `want` of a number. An element of a list and an argument
    /// of a function of std have their own rules.
    pub(super) fn number_place(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        let number = integer(want.ty).is_some()
            || is_float(want.ty)
            || matches!(want.ty, TypeAnn::ScalarBool);
        let own = want.place == ELEMENT || want.place == super::foreign::C_ARGUMENT;
        // The last statement of a function with a result may be a change alone: `m.insert(k, v)`.
        let change = want.place == "the result"
            && matches!(node, Node::MethodCall { method, .. } if matches!(method.as_str(), "insert" | "add"));
        if !number || own || change || self.held.contains(&node.span()) {
            return false;
        }
        let Some(from) = self.address(node, found) else {
            return false;
        };
        let place = format!("{} of type `{}`", want.place, render_type(want.ty));
        self.report_address(&from, node.span(), &place);
        true
    }

    /// Report such a value beside a number in a calculation.
    pub(super) fn beside_number(&mut self, [a, b]: [(&Node, &Ty); 2]) {
        for ((node, own), (_, other)) in [(a, b), (b, a)] {
            let number = match other {
                Ty::Int | Ty::High | Ty::Float => true,
                Ty::Is(ty) | Ty::Free(ty) => integer(ty).is_some() || is_float(ty),
                Ty::Unknown | Ty::Never => false,
            };
            if let Some(from) = self.address(node, own).filter(|_| number) {
                self.report_address(&from, node.span(), "the calculation");
            }
        }
    }

    /// Report such a value in the condition `node`.
    pub(super) fn condition_of_map(&mut self, node: &Node, found: &Ty) -> bool {
        let Some(from) = self.address(node, found) else {
            return false;
        };
        self.report_address(&from, node.span(), "a condition");
        true
    }

    /// The body of a loop over `collection`: the variable of one over a map or a set is a key.
    pub(super) fn each(&mut self, var: &str, collection: &Node, body: &[Node]) {
        let of = self.node(collection, None);
        self.walks_a_number(collection, &of);
        let key = match &of {
            Ty::Is(ty) => keyed(ty).map(|(_, parts)| parts[0].clone()),
            _ => None,
        };
        // A key comes out of the map too, whatever expression the map is.
        let given = key.is_some() || self.of_map(collection);
        let ty = match key {
            // No `let` wrote the type of a number: a place that does not hold it gets a warning.
            Some(key) if integer(&key).is_some() => Ty::Free(key),
            Some(key) => Ty::Is(key),
            None => of.element(),
        };
        let whole = self.whole(collection, &of).map(|whole| whole.element());
        let mark = self.names.len();
        self.bind(var, ty, false);
        self.mark_whole(var, whole);
        if let Some(bound) = self.names.last_mut() {
            bound.of_map = given;
        }
        self.stmts(body, None);
        self.names.truncate(mark);
    }
}

/// Does `op` calculate a number from two numbers?
pub(super) fn calculates(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
    )
}
