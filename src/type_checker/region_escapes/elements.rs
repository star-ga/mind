// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! An element of an array field of a record made in the region: it is a number when the region
//! puts only numbers into that array and nothing else can write into it.

use super::Scan;
use super::parts::pattern_names;
use crate::ast::{Literal, Node};
use crate::type_checker::nerve_walk::{any, for_each_child};

impl Scan<'_> {
    /// `true` when `array` is `name.field` and the region uses `name` in no way that could put
    /// anything but a number into that array: each value of `name` is a record literal whose
    /// `field` is an array literal of numbers, and no call, store or other name is given the
    /// record or the array.
    pub(super) fn holds_numbers(&self, array: &Node) -> bool {
        let Node::FieldAccess {
            receiver, field, ..
        } = array
        else {
            return false;
        };
        let Node::Lit(Literal::Ident(name), _) = receiver.as_ref() else {
            return false;
        };
        self.body.iter().all(|s| self.keeps_numbers(s, name, field))
    }

    fn keeps_numbers(&self, node: &Node, name: &str, field: &str) -> bool {
        match node {
            Node::Closure(..) => false,
            Node::Lit(Literal::Ident(n), _) => n != name,
            Node::Let { name: n, value, .. } | Node::Assign { name: n, value, .. } if n == name => {
                self.made_of_numbers(value, name, field)
            }
            _ if binds(node, name) => false,
            // A read of one element.
            Node::IndexAccess {
                receiver, index, ..
            } if is_field(receiver, name, field) => self.keeps_numbers(index, name, field),
            Node::FieldAccess {
                receiver,
                field: other,
                ..
            } if is_name(receiver, name) => other != field,
            Node::FieldAssign {
                receiver,
                field: other,
                value,
                ..
            } if is_name(receiver, name) => {
                other != field && self.keeps_numbers(value, name, field)
            }
            _ => {
                let mut all = true;
                for_each_child(node, &mut |c| {
                    all = all && self.keeps_numbers(c, name, field);
                });
                all
            }
        }
    }

    fn made_of_numbers(&self, value: &Node, name: &str, field: &str) -> bool {
        let Node::StructLit { fields, .. } = value else {
            return false;
        };
        fields.iter().any(|f| f.name == field)
            && fields.iter().all(|f| {
                if f.name != field {
                    return self.keeps_numbers(&f.value, name, field);
                }
                matches!(&f.value, Node::ArrayLit { elements, .. }
                    if elements.iter().all(|e| self.number(e)))
            })
    }

    /// A number that is no address of the region: a literal, arithmetic of numbers, or a name
    /// from outside that the region does not write.
    fn number(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Int(_), _) => true,
            Node::Lit(Literal::Ident(n), _) => {
                let written = |x: &Node| binds(x, n);
                !self.ptr(node) && !self.body.iter().any(|s| any(s, &written))
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.number(inner),
            Node::Binary { left, right, .. } => self.number(left) && self.number(right),
            _ => false,
        }
    }
}

/// `true` when `node` itself declares or writes the name `name`.
fn binds(node: &Node, name: &str) -> bool {
    match node {
        Node::Let { name: n, .. } | Node::Assign { name: n, .. } => n == name,
        Node::LetTuple { names, .. } => names.iter().any(|n| n == name),
        Node::For { var, .. } | Node::ForEach { var, .. } => var == name,
        Node::Match { arms, .. } => arms.iter().any(|arm| {
            let mut names = Vec::new();
            pattern_names(&arm.pattern, &mut names);
            names.iter().any(|n| n == name)
        }),
        _ => false,
    }
}

fn is_name(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(n), _) if n == name)
}

fn is_field(node: &Node, name: &str, field: &str) -> bool {
    matches!(node, Node::FieldAccess { receiver, field: f, .. }
        if f == field && is_name(receiver, name))
}
