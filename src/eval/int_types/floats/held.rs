// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list or a map of floats that grows keeps whole numbers only: no build stores a float in it.
//! What is read out of it is an integer, so `a[0] / a[1]` of 7 and 2 was 3. A read beside an
//! operator, at a float place and at a name gets the type that the list declares written there.

use super::super::ty::{Ty, above_i64, element, is_float, parts_of_ref};
use super::super::{Engine, Typer};
use super::whole_as_float;
use crate::ast::{Literal, Node, TypeAnn};
use crate::opt::fold::const_int;

/// The collection that `node` reads one value of.
fn read(node: &Node) -> Option<&Node> {
    match node {
        Node::Paren(inner, _) => read(inner),
        Node::IndexAccess { receiver, .. } => Some(receiver),
        Node::MethodCall {
            receiver, method, ..
        } if matches!(method.as_str(), "get" | "last" | "pop") => Some(receiver),
        _ => None,
    }
}

impl Typer<'_> {
    /// Is `list` a name whose list has no written type? Its literal is an array that holds floats.
    fn is_open_list(&self, list: &Node) -> bool {
        matches!(list, Node::Lit(Literal::Ident(name), _)
            if self.bound(name).is_none_or(|bound| bound.open.is_some()))
            || matches!(list, Node::ArrayLit { .. } | Node::MapLit { .. })
    }

    /// Write the type of `node` when it reads a float out of a collection that grows.
    pub(in super::super) fn held_float(&mut self, node: &mut Node) {
        if self.engine == Engine::Updates {
            return;
        }
        let Some(list) = read(node).filter(|list| !self.is_open_list(list)) else {
            return;
        };
        let of = parts_of_ref(self.expr(&mut list.clone()));
        let grows = matches!(&of, Ty::Is(TypeAnn::Generic { name, .. })
            if matches!(name.as_str(), "array" | "map"));
        if let (true, Ty::Is(float)) = (grows, element(of)) {
            if is_float(&float) {
                self.cast(node, &float);
            }
        }
    }

    /// `part` of a literal with floats: a whole number, also a calculated one, is written as the
    /// float.
    pub(in super::super) fn part_as_float(&mut self, part: &mut Node) {
        if whole_as_float(part) {
            self.changed = true;
        } else if let Some(number) = const_int(part).filter(|_| !above_i64(part)) {
            *part = Node::Lit(Literal::Float(number as f64), part.span());
            self.changed = true;
        }
    }

    /// The `let` in `node`: a name without a written type has the type of the float too.
    pub(in super::super) fn held_let(&mut self, node: &mut Node) -> Ty {
        if let Node::Let {
            ann: None, value, ..
        } = node
        {
            self.held_float(value);
        }
        self.hold_word(node);
        self.let_stmt(node)
    }

    /// [`Self::held_float`] for both operands of `node`.
    pub(in super::super) fn held_beside(&mut self, node: &mut Node) {
        if let Node::Binary { left, right, .. } = node {
            self.held_float(left);
            self.held_float(right);
        }
    }

    /// The body of a loop over a collection that grows starts with its name as the float.
    pub(in super::super) fn held_row(
        &mut self,
        var: &str,
        (list, of): (&Node, &Ty),
        body: &mut Vec<Node>,
    ) {
        let grows = matches!(of, Ty::Is(TypeAnn::Generic { name, .. }) if name == "array");
        let Ty::Is(float) = element(of.clone()) else {
            return;
        };
        let span = body.first().map(Node::span);
        let (true, true, Some(span)) = (grows, is_float(&float), span) else {
            return;
        };
        if self.engine == Engine::Updates || self.is_open_list(list) {
            return;
        }
        let mut value = Node::Lit(Literal::Ident(var.to_string()), span);
        self.cast(&mut value, &float);
        let row = Node::Let {
            name: var.to_string(),
            mutable: false,
            ann: Some(float),
            value: Box::new(value),
            span,
        };
        body.insert(0, row);
    }
}
