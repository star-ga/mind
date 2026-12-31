// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of a function that hold a record which only a literal of the function can have made.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{FnDefData, Literal, Node, TypeAnn};
use crate::eval::lower::collection_result::bound_names;
use crate::type_checker::nerve_walk;

use super::super::written;

/// What one function does with its names.
#[derive(Default)]
pub(super) struct Names<'a> {
    /// A name whose value is a literal of its own type, or a list of such literals.
    made: BTreeSet<&'a str>,
    /// A name that gets another value.
    changed: BTreeSet<&'a str>,
    /// How often the function binds a name, and how often it uses one but for `name[i]` and
    /// `name.length`.
    bound: BTreeMap<&'a str, usize>,
    uses: BTreeMap<&'a str, isize>,
}

fn name_of(node: &Node) -> Option<&str> {
    match written(node) {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        _ => None,
    }
}

/// The record whose literal `node` is, or of which it lists literals.
fn made_as(node: &Node) -> Option<&str> {
    match written(node) {
        Node::StructLit { name, .. } => Some(name),
        Node::ArrayLit { elements, .. } => {
            let first = made_as(elements.first()?)?;
            let one = elements.iter().all(|part| made_as(part) == Some(first));
            one.then_some(first)
        }
        _ => None,
    }
}

/// The record that a written type names, alone or in a list.
fn record_of(ty: &TypeAnn) -> Option<&str> {
    match ty {
        TypeAnn::Named(name) => Some(name),
        TypeAnn::Generic { args, .. } => record_of(args.first()?),
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => record_of(element),
        _ => None,
    }
}

impl<'a> Names<'a> {
    /// `constants` are the names that the module binds outside of its functions.
    pub(super) fn of(fd: &'a FnDefData, constants: &BTreeSet<&'a str>) -> Self {
        let mut names = Self {
            bound: constants.iter().map(|name| (*name, 1)).collect(),
            ..Self::default()
        };
        for param in &fd.params {
            *names.bound.entry(&param.name).or_default() += 1;
        }
        for stmt in &fd.body {
            nerve_walk::walk(stmt, &mut |node| names.note(node));
        }
        names
    }

    fn note(&mut self, node: &'a Node) {
        bound_names(node, &mut |name| *self.bound.entry(name).or_default() += 1);
        let (used, by) = match node {
            Node::Let {
                name, ann, value, ..
            } => {
                let is_typed = |made| ann.as_ref().is_none_or(|ty| record_of(ty) == Some(made));
                if made_as(value).is_some_and(is_typed) {
                    self.made.insert(name);
                }
                return;
            }
            Node::Assign { name, .. } => {
                self.changed.insert(name);
                return;
            }
            Node::Lit(Literal::Ident(name), _) => (Some(name.as_str()), 1),
            Node::IndexAccess { receiver, .. } => (name_of(receiver), -1),
            Node::FieldAccess {
                receiver, field, ..
            } if field == "length" => (name_of(receiver), -1),
            _ => return,
        };
        if let Some(name) = used {
            *self.uses.entry(name).or_default() += by;
        }
    }

    /// Is `node` a record that only a literal of the function can have made?
    pub(super) fn is_own(&self, node: &Node) -> bool {
        let made = |name: &str| {
            let once = self.bound.get(name) == Some(&1);
            once && self.made.contains(name) && !self.changed.contains(name)
        };
        match written(node) {
            Node::IndexAccess { receiver, .. } => name_of(receiver)
                .is_some_and(|name| made(name) && self.uses.get(name).is_none_or(|n| *n == 0)),
            node => name_of(node).is_some_and(made),
        }
    }
}
