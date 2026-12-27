// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types that names have at a loop with an attribute, and those that a closure captures.
//!
//! `#[collapse]` runs before the lowering and replaces a loop only when its arithmetic is that of
//! the closed form (`opt::collapse`). It reads the types that this pass gives to the program, so
//! a replaced loop computes with the types of the written one.

use std::cell::RefCell;
use std::collections::BTreeMap;

use super::ty::Ty;
use super::{Engine, Typer, elaborate, lowering_table};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::closures::node_children_ref;
use crate::eval::type_aliases::LocalTypeAliases;

/// By the span of a loop or a closure: each name that it reads or captures, with its type; `None`
/// when no declaration gives the type.
pub(crate) type NamesAt = BTreeMap<(usize, usize), BTreeMap<String, Option<TypeAnn>>>;

pub(crate) fn names_at(module: &Module) -> NamesAt {
    let aliases = LocalTypeAliases::new(&module.items);
    let _aliases = aliases.install();
    crate::eval::callees::install(module, &aliases);
    let sink = RefCell::new(NamesAt::default());
    let mut table = lowering_table(module);
    table.names_at = Some(&sink);
    elaborate(module, Typer::new(&table, Engine::Lowering));
    sink.into_inner()
}

impl Typer<'_> {
    /// Record the names that the loop `node` reads. A function that is typed again records them
    /// again.
    pub(super) fn note_names(&self, node: &Node) {
        let Some(sink) = self.decls.names_at() else {
            return;
        };
        let Node::For { attrs, .. } = node else {
            return;
        };
        if attrs.is_empty() {
            return;
        }
        let mut found = BTreeMap::new();
        self.read_names(node, &mut found);
        let span = node.span();
        sink.borrow_mut().insert((span.start(), span.end()), found);
    }

    /// Record the names that the closure at `span` captures.
    pub(super) fn note_captures(&self, span: Span, captures: &[String]) {
        if let Some(sink) = self.decls.names_at() {
            let types = captures
                .iter()
                .map(|name| (name.clone(), self.settled(name, span)));
            sink.borrow_mut()
                .insert((span.start(), span.end()), types.collect());
        }
    }

    fn read_names(&self, node: &Node, found: &mut BTreeMap<String, Option<TypeAnn>>) {
        match node {
            Node::Lit(Literal::Ident(name), span) | Node::Assign { name, span, .. } => {
                found.insert(name.clone(), self.settled(name, *span));
            }
            // A local name that is called hides the function of that name.
            Node::Call { callee, .. } if self.bound(callee).is_some() => {
                found.insert(callee.clone(), None);
            }
            _ => {}
        }
        for child in node_children_ref(node) {
            self.read_names(child, found);
        }
    }

    fn settled(&self, name: &str, span: Span) -> Option<TypeAnn> {
        let ty = self.literal(&Literal::Ident(name.to_string()), span);
        match ty.or_i64() {
            Ty::Is(ty) => Some(ty),
            _ => None,
        }
    }
}
