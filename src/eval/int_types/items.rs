// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The walk over the items of a module: the typed copy of each one that lost a type.

use std::collections::BTreeMap;

use super::{Engine, Typer};
use crate::ast::{FnDefData, Module, Node};
use crate::eval::closures::node_children_mut;
use crate::eval::one_tuple;
use crate::eval::operand_order::is_statement;

/// Write the compiled form of each tuple of one element in `node`. The pass types a value more than
/// once, so this comes last: behind it `(e,)` has the type of `e`.
fn flatten(node: &mut Node) {
    one_tuple::value(node);
    match node {
        Node::Match { arms, .. } => {
            for arm in arms {
                one_tuple::flatten(&mut arm.pattern);
            }
        }
        // `node_children_mut` stops at a body of its own.
        Node::FnDef(fd, _) => fd.body.iter_mut().for_each(flatten),
        Node::Closure(data, _) => data.body.iter_mut().for_each(flatten),
        _ => {}
    }
    node_children_mut(node).into_iter().for_each(flatten);
}

impl Typer<'_> {
    /// Read the numbers of `module` whose text says more than their value.
    pub(super) fn numbers_of(&mut self, module: &Module) {
        self.float.rounded = super::floats::single::of(module);
        self.whole = super::whole::of(module);
    }

    /// The items of `module` in which a type was lost, typed, each with its index.
    pub(super) fn items(&mut self, module: &Module) -> Vec<(usize, Node)> {
        let mut typed: Vec<(usize, Node)> = Vec::new();
        self.numbers_of(module);
        let mut script = self.script(module);
        // Module-level bindings first: a function above them reads them too.
        for functions in [false, true] {
            for (at, item) in module.items.iter().enumerate() {
                if functions == matches!(item, Node::FnDef(..) | Node::Block { .. }) {
                    let one = script.remove(&at);
                    let now = self.item(one.as_ref().unwrap_or(item)).or(one);
                    typed.extend(now.map(|item| (at, item)));
                }
            }
        }
        typed
    }

    /// The statements of a script, typed as the body of one function, each with its index: what a
    /// later one shows of a name holds for the ones before it. None when no type was lost.
    fn script(&mut self, module: &Module) -> BTreeMap<usize, Node> {
        let declares = |item: &Node| match item {
            Node::Block { stmts, .. } => !stmts.iter().all(is_statement),
            _ => !is_statement(item),
        };
        let items = module.items.iter().enumerate();
        let (at, body): (Vec<usize>, Vec<Node>) = items
            .filter(|(_, item)| !declares(item))
            .map(|(at, item)| (at, item.clone()))
            .unzip();
        let runs = body.iter().any(|item| !matches!(item, Node::Let { .. }));
        if self.engine == Engine::Updates || body.len() < 2 || !runs {
            return BTreeMap::new();
        }
        let before = std::mem::replace(&mut self.changed, false);
        let mut whole = FnDefData {
            is_pub: false,
            is_test: false,
            name: String::new(),
            type_params: Vec::new(),
            params: Vec::new(),
            ret_type: None,
            body,
            reap_threshold: None,
            attrs: Vec::new(),
        };
        self.function(&mut whole);
        let changed = std::mem::replace(&mut self.changed, before);
        self.changed |= changed;
        match changed {
            true => at.into_iter().zip(whole.body).collect(),
            false => BTreeMap::new(),
        }
    }

    /// The typed copy of a module-level item, when a type in it was lost.
    pub(super) fn item(&mut self, item: &Node) -> Option<Node> {
        let before = std::mem::replace(&mut self.changed, false);
        let mut typed = item.clone();
        let name = match item {
            Node::FnDef(fd, _) => Some(&fd.name),
            Node::Const { name, .. } => Some(name),
            _ => None,
        };
        let _scope = name.and_then(|name| self.decls.enter(name));
        match &mut typed {
            Node::FnDef(fd, _) => self.function(fd),
            Node::Block { stmts, .. } => {
                for stmt in stmts {
                    if let Some(typed) = self.item(stmt) {
                        *stmt = typed;
                    }
                }
            }
            other => {
                self.expr(other);
            }
        }
        if std::mem::take(&mut self.ones) && self.engine == Engine::Lowering {
            flatten(&mut typed);
            self.changed = true;
        }
        let changed = std::mem::replace(&mut self.changed, before);
        self.changed |= changed;
        changed.then_some(typed)
    }
}
