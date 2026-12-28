// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The places that work with the value of a form: an operator, `print`, an index, the value
//! that a `match` compares, an element of a container. Each is judged as an argument of a
//! parameter with a written number type is, so a call of no result is reported there too.

use super::super::End;
use super::loops::is_false;
use super::{Local, NOTHING, Need, VALUE, Walk};
use crate::ast::{Literal, MatchArm, Node, Pattern, TypeAnn};
use crate::type_checker::nerve_walk::for_each_child;

const NUMBER: &TypeAnn = &TypeAnn::ScalarI64;
const OPERAND: Need<'static> = Need {
    judged: true,
    ty: Some(NUMBER),
    ..NOTHING
};
/// A side of `==`: not judged alone, and the end of an imported call is asked for.
const SIDE: Need<'static> = Need {
    tail: true,
    ..NOTHING
};

impl<'a> Walk<'a, '_> {
    /// Is `node` a name that has a value on some paths only? An operator takes it, as before.
    fn on_some_paths(&self, node: &Node) -> bool {
        matches!(node, Node::Lit(Literal::Ident(name), _)
            if matches!(self.local(name), Some(Local::Assigned)))
    }

    fn operand(&mut self, node: &'a Node) {
        let open = self.on_some_paths(node);
        self.visit(node, if open { NOTHING } else { OPERAND });
    }

    /// Does the container `receiver` hold values where `value` goes? One whose written type
    /// has a unit part takes unit. With no written type, `()` itself is taken as before.
    pub(super) fn stores(&self, receiver: &'a Node, value: &Node) -> bool {
        if self.on_some_paths(value) {
            return false;
        }
        let unit = |ann: &TypeAnn| !self.facts.has_value(ann);
        match self.declared(receiver) {
            Some(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }) => !unit(element),
            Some(TypeAnn::Generic { args, .. }) => !args.iter().any(unit),
            _ => !matches!(value, Node::Tuple { .. }),
        }
    }

    /// The value that a `match` looks at. A pattern that compares it needs a number; a name
    /// binds whatever is there.
    pub(super) fn scrutinee(&mut self, value: &'a Node, arms: &[MatchArm]) {
        let compares = |p: &Pattern| match p {
            Pattern::Literal(_) | Pattern::EnumVariant { .. } | Pattern::EnumStruct { .. } => true,
            Pattern::Tuple(parts) => !parts.is_empty(),
            Pattern::Ident(_) | Pattern::Wildcard => false,
        };
        if arms.iter().any(|a| compares(&a.pattern)) {
            self.operand(value);
        } else {
            let read = arms.iter().any(|a| !matches!(a.pattern, Pattern::Wildcard));
            self.visit(value, if read { VALUE } else { NOTHING });
        }
    }

    /// Two units are equal. A unit beside a value is a form with no value.
    pub(super) fn compare(&mut self, left: &'a Node, right: &'a Node) -> End {
        let sides = [left, right].map(|side| (side, self.visit(side, SIDE)));
        if sides.iter().any(|(_, end)| *end != End::Unit) {
            let units = sides.iter().filter(|(_, end)| *end == End::Unit);
            units.for_each(|(side, _)| {
                // `()` beside a number is refused by the rule on operand types.
                if !self.on_some_paths(side) {
                    self.report(side, !matches!(side, Node::Tuple { .. }));
                }
            });
        }
        End::Value
    }

    /// Each form that has no arm of its own in `visit`.
    pub(super) fn other(&mut self, node: &'a Node) -> End {
        match node {
            Node::Binary { left, right, .. }
            | Node::Logical { left, right, .. }
            | Node::Bitwise { left, right, .. } => {
                self.operand(left);
                self.operand(right);
            }
            Node::Neg { operand, .. }
            | Node::Not { operand, .. }
            | Node::BitNot { operand, .. } => self.operand(operand),
            Node::Print { args, .. } => args.iter().for_each(|arg| self.operand(arg)),
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.operand(receiver);
                self.operand(index);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                self.operand(receiver);
                self.operand(index);
                let stored = self.stores(receiver, value);
                self.visit(value, if stored { OPERAND } else { VALUE });
            }
            _ => for_each_child(node, &mut |child| {
                self.visit(child, VALUE);
            }),
        }
        match node {
            Node::Assert { cond, .. } if is_false(cond) => End::Never,
            Node::IndexAssign { .. } | Node::Print { .. } | Node::Assert { .. } => End::Unit,
            _ => End::Value,
        }
    }
}

/// Is `node` the written unit `()`, also in parentheses?
pub(super) fn is_written_unit(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_written_unit(inner),
        node => matches!(node, Node::Tuple { elements, .. } if elements.is_empty()),
    }
}
