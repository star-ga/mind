// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The parts of a tuple made in the region: a part that is a number is no allocation,
//! although the tuple that holds it is one. A further name of the tuple has the same parts
//! when the region uses the tuple only by its parts and its names.

use std::collections::BTreeSet;

use super::facts::is_alloc;
use super::{Scan, Var};
use crate::ast::{Literal, Node, Pattern};
use crate::type_checker::nerve_walk::{any, for_each_child};

/// The part number that stands for the whole tuple.
pub(super) const ALL: usize = usize::MAX;

impl Scan<'_> {
    /// `true` when `t.0` reads a part of a local tuple that is known to be no allocation.
    pub(super) fn clean_part(&self, node: &Node) -> bool {
        let Node::FieldAccess {
            receiver, field, ..
        } = node
        else {
            return false;
        };
        field.parse().is_ok_and(|i| self.clean_element(receiver, i))
    }

    /// `true` when element `i` of the tuple `value` is known to be no allocation.
    pub(super) fn clean_element(&self, value: &Node, i: usize) -> bool {
        match value {
            Node::Tuple { elements, .. } => elements.get(i).is_some_and(|e| self.plain(e)),
            Node::Lit(Literal::Ident(name), _) => {
                let Var::Local(id) = self.resolve(name) else {
                    return false;
                };
                let dirty = |i| self.dirty.contains(&(id, i));
                self.tuples.contains(&id) && !dirty(i) && !dirty(ALL)
            }
            _ => false,
        }
    }

    /// The names that `pattern` takes out of `value`, each with "may be an allocation": a
    /// name at a place of a tuple pattern takes that element alone, and one at a place of a
    /// variant takes the payload there, which goes by its declared type.
    pub(super) fn bound_by(
        &self,
        pattern: &Pattern,
        value: &Node,
        points: bool,
    ) -> Vec<(String, bool)> {
        let mut names = Vec::new();
        let (items, scalar) = match pattern {
            Pattern::Tuple(items) => (items, None),
            Pattern::EnumVariant { path, args } => {
                let places = self.facts.scalar_payloads.get(path);
                (
                    args,
                    Some(places.filter(|_| points && !self.makes_address())),
                )
            }
            _ => {
                pattern_names(pattern, &mut names);
                return names.into_iter().map(|n| (n, points)).collect();
            }
        };
        let mut bound = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let clean = match scalar {
                None => self.clean_element(value, i),
                Some(places) => places.is_some_and(|places| places.get(i) == Some(&true)),
            };
            let points = points && !clean;
            pattern_names(item, &mut names);
            bound.extend(names.drain(..).map(|n| (n, points)));
        }
        bound
    }

    /// Does the region make an address as a number, by a raw allocation or a cast? An `i64` may
    /// hold it then.
    fn makes_address(&self) -> bool {
        let address = |node: &Node| match node {
            Node::Call { callee, .. } => is_alloc(callee),
            Node::As { expr, .. } => self.ptr(expr),
            _ => false,
        };
        self.body.iter().any(|node| any(node, &address))
    }

    /// Points at nothing of the region. A call must say by its declared type that it gives a
    /// number; a value of several ways is not judged.
    fn plain(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.plain(inner),
            Node::Call { callee, .. } if !self.facts.scalar_fns.contains(callee) => false,
            Node::MethodCall { .. } | Node::If { .. } | Node::Match { .. } => false,
            Node::Block { .. } => false,
            _ => !self.ptr(node),
        }
    }

    /// Note the parts of the binding that `let` declares next: a tuple literal gives its
    /// own, a name of a tuple of the region gives those of that tuple.
    pub(super) fn note_let(&mut self, value: &Node) {
        let id = self.next;
        if matches!(value, Node::Tuple { .. }) {
            self.note_parts(id, value);
            return;
        }
        let Node::Lit(Literal::Ident(name), _) = value else {
            return;
        };
        let Var::Local(source) = self.resolve(name) else {
            return;
        };
        if self.tuples.contains(&source) && only_parts(self.body, name, &mut BTreeSet::new()) {
            self.tuples.insert(id);
            self.links.insert((id, source));
        }
    }

    /// What is stored in a part of a tuple is in that part under each later name of it. A
    /// source is declared before its name, so one pass in this order follows a chain.
    pub(super) fn share_parts(&mut self) {
        for &(name, source) in &self.links {
            let parts = self.dirty.range((source, 0)..=(source, ALL));
            let shared: Vec<usize> = parts.map(|&(_, part)| part).collect();
            self.dirty
                .extend(shared.into_iter().map(|part| (name, part)));
        }
    }

    /// Note what `value` puts into the parts of binding `id`; a value that is no tuple
    /// literal makes all of them unknown.
    pub(super) fn note_parts(&mut self, id: usize, value: &Node) {
        let Node::Tuple { elements, .. } = value else {
            self.dirty.insert((id, ALL));
            return;
        };
        self.tuples.insert(id);
        for (i, element) in elements.iter().enumerate() {
            if !self.plain(element) {
                self.dirty.insert((id, i));
            }
        }
    }
}

pub(super) fn pattern_names(p: &Pattern, out: &mut Vec<String>) {
    match p {
        Pattern::Ident(n) => out.push(n.clone()),
        Pattern::EnumVariant { args, .. } => args.iter().for_each(|a| pattern_names(a, out)),
        Pattern::Tuple(items) => items.iter().for_each(|a| pattern_names(a, out)),
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, a)| pattern_names(a, out))
        }
        _ => {}
    }
}

/// `true` when the tuple `name` is used in the region only by its parts and by further names
/// of it that are used in the same way: then no call and no raw store is given the tuple.
fn only_parts<'a>(body: &'a [Node], name: &'a str, seen: &mut BTreeSet<&'a str>) -> bool {
    !seen.insert(name)
        || body.iter().all(|s| {
            let mut further = |other: &'a str| only_parts(body, other, seen);
            only_fields(s, name, &mut |_| {}, &mut further)
        })
}

/// `true` when `node` uses `name` in no way but as the record of a field. `stored` hears of
/// each field that is stored, and `further` judges each `let x = name`.
pub(super) fn only_fields<'a>(
    node: &'a Node,
    name: &str,
    stored: &mut dyn FnMut(&str),
    further: &mut dyn FnMut(&'a str) -> bool,
) -> bool {
    match node {
        Node::Closure(..) => false,
        Node::Lit(Literal::Ident(n), _) => n != name,
        Node::Assign { name: n, value, .. } => {
            n != name && only_fields(value, name, stored, further)
        }
        Node::FieldAccess { receiver, .. } if is_name(receiver, name) => true,
        Node::FieldAssign {
            receiver,
            field,
            value,
            ..
        } if is_name(receiver, name) => {
            stored(field);
            only_fields(value, name, stored, further)
        }
        Node::Let {
            name: other, value, ..
        } if is_name(value, name) => further(other),
        _ => {
            let mut all = true;
            for_each_child(node, &mut |c| {
                all = all && only_fields(c, name, stored, further);
            });
            all
        }
    }
}

fn is_name(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(n), _) if n == name)
}
