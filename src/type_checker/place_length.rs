// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The length of a fixed array is part of its type: an index that a place of `[T; M]` allows
//! lies behind a value of a `[T; N]` with a smaller `N`. Such a value is E2001 at a place that
//! declares the longer length (a parameter, a field, an element, a result). A name may take it,
//! and then what the program does with the name decides: E2001 where a written index at or past
//! `N` is surely used, or where the name goes to a place of the longer length; else a warning.
//! Only an assignment whose uses all lie inside is silent. A literal of another
//! length is refused where it is written (the parent modules).
//!
//! Only the length that a declaration gives to a name, a result, a field, an element or a tuple
//! part is judged. An assignment may give a name a value of another length, so the length of a
//! name that its function assigns is not sure. It is sure again behind assignments of a
//! shorter value on every way (`flow`).

use std::collections::{BTreeMap, BTreeSet};

#[path = "place_length/flow.rs"]
mod flow;
#[path = "place_length/uses.rs"]
mod uses;

use uses::{Uses, makes};

use super::{Type, Walk};
use crate::ast::{Literal, Module, Node, Pattern, TypeAnn};
use crate::diagnostics::{Severity, VALUE_CHANGE_CODE};
use crate::doc::render_type;
use crate::type_checker::{TYPE_ERR_CODE, diag_from_span, nerve_walk};

/// What the walk knows of the names that take a value.
#[derive(Default)]
pub(super) struct Names {
    /// By the place of the value: what the program does with the name.
    uses: BTreeMap<usize, Uses>,
    /// By the place where such a name stands alone: the shorter length that it holds.
    held: BTreeMap<usize, u32>,
    /// The names that may hold a shorter value here.
    flow: flow::Flow,
}

impl Names {
    pub(super) fn of(module: &Module) -> Self {
        let mut names = Self::default();
        names.flow.shared = shared(module);
        names
    }

    /// The name that stands at `at` holds `length` elements: the shortest one counts.
    fn hold(&mut self, at: usize, length: u32) {
        let held = self.held.entry(at).or_insert(length);
        *held = length.min(*held);
    }
}

fn binds(pattern: &Pattern, name: &str) -> bool {
    match pattern {
        Pattern::Ident(of) => of == name,
        Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
            args.iter().any(|part| binds(part, name))
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, part)| binds(part, name)),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// Can the function leave, or a loop go on, from inside of `node`?
fn may_leave(node: &Node) -> bool {
    let mut leaves = false;
    nerve_walk::walk(node, &mut |part| {
        leaves |= matches!(
            part,
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } | Node::Try { .. }
        );
    });
    leaves
}

/// The places that give the value of `node`.
fn tails(node: &Node, out: &mut Vec<usize>) {
    match node {
        Node::Paren(inner, _) => tails(inner, out),
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
            stmts.last().into_iter().for_each(|last| tails(last, out));
        }
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let other = else_branch.iter().filter_map(|branch| branch.last());
            let last = then_branch.last().into_iter().chain(other);
            last.for_each(|last| tails(last, out));
        }
        Node::Match { arms, .. } => arms.iter().for_each(|arm| tails(&arm.body, out)),
        _ => out.push(node.span().start()),
    }
}

/// Every name that some statement of `nodes` assigns.
pub(super) fn assigned(nodes: &[Node]) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for item in nodes {
        nerve_walk::walk(item, &mut |node| {
            if let Node::Assign { name, .. } = node {
                names.insert(name.clone());
            }
        });
    }
    names
}

/// The names of the module that some statement assigns: each function can see them.
pub(super) fn shared(module: &Module) -> BTreeSet<String> {
    let mut names = assigned(&module.items);
    names.retain(|name| {
        let binds = |item: &Node| matches!(item, Node::Let { name: of, .. } if of == name);
        module.items.iter().any(binds)
    });
    names
}

/// The name that `node` is, or is a field or an element of.
fn root(node: &Node) -> Option<&str> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) => root(inner),
        Node::FieldAccess { receiver, .. } | Node::IndexAccess { receiver, .. } => root(receiver),
        _ => None,
    }
}

/// Does a value of the type `got` have fewer elements somewhere than `want` asks for?
fn shorter(want: &TypeAnn, got: &TypeAnn) -> bool {
    match (want, got) {
        (
            TypeAnn::Array {
                element: a,
                length: m,
            },
            TypeAnn::Array {
                element: b,
                length: n,
            },
        ) => n < m || (n == m && shorter(a, b)),
        (TypeAnn::Tuple { elements: a }, TypeAnn::Tuple { elements: b }) if a.len() == b.len() => {
            a.iter().zip(b).any(|(a, b)| shorter(a, b))
        }
        _ => false,
    }
}

impl Walk<'_> {
    /// Note what the statements behind `list[at]` do with the name that it gives a value.
    pub(super) fn follow(&mut self, list: &[Node], at: usize) {
        let (name, value, mut complete) = match &list[at] {
            Node::Let { name, value, .. } => (name, value, true),
            // An assignment is followed only in the list that makes the name.
            Node::Assign { name, value, .. } => {
                let binds = |item: &Node| matches!(item, Node::Let { name: of, .. } if of == name);
                (name, value, list[..at].iter().any(binds))
            }
            _ => return,
        };
        let mut found = Uses {
            declared: matches!(list[at], Node::Let { .. }),
            ..Uses::default()
        };
        // A list on a way of its own, or behind a way out, does not run each time.
        let mut certain = self.names.flow.depth == 0;
        for node in &list[at + 1..] {
            match node {
                // A `let` of the name ends it only where it was made: `complete` holds then.
                Node::Let {
                    name: of, value, ..
                } if of == name => {
                    found.scan(value, name, certain);
                    break;
                }
                Node::Assign {
                    name: of, value, ..
                } if of == name => {
                    found.scan(value, name, certain);
                    // Behind a way out, the value may go on with the earlier one.
                    complete |= certain;
                    break;
                }
                _ => {
                    certain &= !uses::assigns(node, name);
                    found.scan(node, name, certain);
                }
            }
            // Another name of this spelling starts here.
            if makes(node, name) {
                break;
            }
            certain &= !may_leave(node);
        }
        found.unseen |= !complete;
        let mut places = Vec::new();
        tails(value, &mut places);
        // Where several places can give the value, each of them is one way.
        if places.len() > 1 {
            found.some = found.some.max(found.sure.take());
            found.passed.clear();
        }
        let found = places.into_iter().map(|at| (at, found.clone()));
        self.names.uses.extend(found);
    }

    pub(super) fn array_fit(&mut self, node: &Node, want: Option<&TypeAnn>, got: &Type) {
        // A cast says its own type.
        if matches!(node, Node::As { .. }) {
            return;
        }
        let Some((want, got)) = want.zip(got.as_ref()) else {
            return;
        };
        let at = node.span().start();
        // A name that took a shorter value holds that length, whatever it declares.
        let held = self.names.held.get(&at).copied();
        let length = match (want, got) {
            (TypeAnn::Array { length: m, .. }, TypeAnn::Array { length: n, .. }) => {
                let n = held.unwrap_or(*n);
                (n < *m).then_some(n)
            }
            _ => None,
        };
        if let Some(length) = length {
            self.names.flow.values.insert(at, length);
        }
        if length.is_none() && !shorter(want, got) {
            return;
        }
        let outside = |index: Option<i64>| {
            let bounds = index.zip(length);
            bounds.is_some_and(|(index, n)| index >= i64::from(n))
        };
        let assigned = root(node).is_some_and(|name| self.assigned.contains(name));
        let sure_length = held.is_some() || !assigned;
        let mut code = if sure_length {
            TYPE_ERR_CODE
        } else {
            VALUE_CHANGE_CODE
        };
        // A name takes the value: what the program does with the name decides.
        if let Some(uses) = self.names.uses.get(&at).cloned() {
            if let Some(n) = length {
                for passed in &uses.passed {
                    self.names.hold(*passed, n);
                }
            }
            if !(sure_length && outside(uses.sure)) {
                let inside = !outside(uses.sure) && !outside(uses.some);
                // A `let` that says the longer length is said also where no index is outside.
                if !uses.declared && !uses.unseen && inside {
                    return;
                }
                code = VALUE_CHANGE_CODE;
            }
        }
        let want = render_type(want);
        let got = match (got, length) {
            (TypeAnn::Array { element, .. }, Some(length)) => render_type(&TypeAnn::Array {
                element: element.clone(),
                length,
            }),
            _ => render_type(got),
        };
        let mut message = format!("type mismatch: expected `{want}`, found `{got}`");
        if code != TYPE_ERR_CODE {
            message += ": an index that the place allows can lie outside of the value; give the \
                        place the length of the value";
        }
        let mut found = diag_from_span(self.src, self.file, message, node.span(), code);
        if code != TYPE_ERR_CODE {
            found.severity = Severity::Warning;
        }
        let known = |old: &super::Pretty| old.code == found.code && old.span == found.span;
        if !self.errors.iter().any(known) {
            self.errors.push(found);
        }
    }
}
