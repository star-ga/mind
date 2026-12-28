// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a function that comes to its end without one is 0, as its warning says.
//!
//! The lowering gives a function the value of its last statement. A binding, an assignment and a
//! call of a function with no result leave a value there that no line gives. [`close`] writes a 0
//! behind such a statement, on each way that ends in one: one place, before the lowering. A
//! function that is not warned, and one that gives 0 already, keep their bytes.

use std::collections::{BTreeMap, BTreeSet};

use super::walk::Walk;
use super::{Facts, at};
use crate::ast::{FnDefData, Literal, Module, Node, TypeAnn};
use crate::eval::lower::collection_result::{functions, value_reads};

/// The places of the statements that end a way and give no value.
type Open = BTreeSet<(usize, usize)>;

/// `module` with a 0 at the end of each open way, or `None` where no statement leaves a value. The
/// lowering gives some of them 0 already (`lowered`) and `mindc test` does not.
pub(crate) fn close(module: &Module, lowered: bool) -> Option<Module> {
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let untyped = defs.iter().filter(|(_, def)| def.ret_type.is_none());
    let untyped: BTreeSet<String> = untyped.map(|(name, _)| name.clone()).collect();
    // A look at the last statements: most files have no such function and need no facts. The
    // place of a function in the list is its key: a module of the evaluator joins several files.
    let own = |name: &str, def: &FnDefData| name != "main" || def.ret_type.is_some();
    let (typed, mut some): (Vec<_>, Vec<_>) = (defs.into_iter().enumerate())
        .filter(|(_, (name, def))| own(name, def) && may_leave(&def.body, &untyped))
        .partition(|(_, (_, def))| def.ret_type.is_some());
    if typed.is_empty() && some.is_empty() {
        return None;
    }
    let facts = Facts::of(module);
    // Without a result type only a read is warned, and only of a function that may give a value.
    some.retain(|(_, (_, def))| Walk::gives_on_some_way(&facts, def));
    let names: BTreeSet<String> = some.iter().map(|(_, (name, _))| name.clone()).collect();
    if !names.is_empty()
        && value_reads(module, BTreeSet::new(), names, &|_, _, _| false)
            .1
            .is_empty()
    {
        some.clear();
    }
    let warned = |def: &FnDefData| def.ret_type.as_ref().is_none_or(|ty| facts.has_value(ty));
    let warned = typed
        .iter()
        .chain(&some)
        .filter(|(_, (_, def))| warned(def));
    let open = |def| Walk::ways(&facts, def).1.into_iter().map(at).collect();
    let open: BTreeMap<usize, Open> = warned.map(|(key, (_, def))| (*key, open(*def))).collect();
    let mut closed = module.clone();
    let mut close = Close {
        lowered,
        changed: false,
        next: 0,
    };
    close.items(&mut closed.items, &open);
    close.changed.then_some(closed)
}

/// May the last statement of `body`, on one of its ways, leave a value that no line gives?
fn may_leave(body: &[Node], untyped: &BTreeSet<String>) -> bool {
    let of = |node: &Node| may_leave(std::slice::from_ref(node), untyped);
    match body.last() {
        Some(
            Node::Let { .. }
            | Node::LetTuple { .. }
            | Node::Assign { .. }
            | Node::IndexAssign { .. },
        ) => true,
        Some(Node::Call { callee, .. }) => untyped.contains(callee),
        Some(Node::MethodCall { method, .. }) => {
            let is_it =
                |name: &String| (name.strip_suffix(&**method)).is_some_and(|n| n.ends_with('_'));
            untyped.iter().any(is_it)
        }
        Some(Node::Block { stmts, .. } | Node::Region { body: stmts, .. }) => {
            may_leave(stmts, untyped)
        }
        Some(Node::If {
            then_branch,
            else_branch,
            ..
        }) => {
            may_leave(then_branch, untyped)
                || (else_branch.as_ref()).is_some_and(|other| may_leave(other, untyped))
        }
        Some(Node::Match { arms, .. }) => arms.iter().any(|arm| of(&arm.body)),
        _ => false,
    }
}

struct Close {
    lowered: bool,
    changed: bool,
    /// The functions so far, as [`functions`] lists them.
    next: usize,
}

impl Close {
    fn items(&mut self, items: &mut [Node], open: &BTreeMap<usize, Open>) {
        for item in items {
            match item {
                Node::FnDef(def, _) => {
                    let ways = open.get(&self.next);
                    self.next += 1;
                    let zero = match &def.ret_type {
                        Some(TypeAnn::ScalarF64 | TypeAnn::ScalarF32) => Literal::Float(0.0),
                        _ => Literal::Int(0),
                    };
                    if let Some(open) = ways {
                        self.way(&mut def.body, open, &zero, true);
                    }
                }
                Node::Block { stmts, .. } => self.items(stmts, open),
                Node::ImplBlock { methods, .. } => self.items(methods, open),
                _ => {}
            }
        }
    }

    /// Write `zero` behind the last statement of `stmts`, or of the ways inside of it.
    fn way(&mut self, stmts: &mut Vec<Node>, open: &Open, zero: &Literal, body: bool) {
        let Some(span) = stmts.last().map(Node::span) else {
            return;
        };
        if open.contains(&at(span)) {
            if !self.lowered || leaves(stmts, body) {
                stmts.push(Node::Lit(zero.clone(), span));
                self.changed = true;
            }
            return;
        }
        match stmts.last_mut() {
            Some(Node::Block { stmts, .. } | Node::Region { body: stmts, .. }) => {
                self.way(stmts, open, zero, false);
            }
            Some(Node::If {
                then_branch,
                else_branch,
                ..
            }) => {
                for branch in std::iter::once(then_branch).chain(else_branch) {
                    self.way(branch, open, zero, false);
                }
            }
            Some(Node::Match { arms, .. }) => {
                for arm in arms {
                    let span = arm.body.span();
                    if !matches!(arm.body, Node::Block { .. }) && open.contains(&at(span)) {
                        let stmts = vec![arm.body.clone()];
                        arm.body = Node::Block { stmts, span };
                    }
                    if let Node::Block { stmts, .. } = &mut arm.body {
                        self.way(stmts, open, zero, false);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Does the lowering find another value than 0 at the end of `stmts`? In the `body` of a function
/// a binding is passed over: the statement before it counts.
fn leaves(stmts: &[Node], body: bool) -> bool {
    let binds = |node: &&Node| {
        matches!(
            node,
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. }
        )
    };
    match stmts.iter().rev().find(|node| !(body && binds(node))) {
        None => false,
        Some(Node::While { .. } | Node::For { .. } | Node::ForEach { .. } | Node::Print { .. }) => {
            false
        }
        Some(Node::Return { .. } | Node::Break { .. } | Node::Continue { .. }) => false,
        Some(Node::FieldAssign { .. }) => false,
        Some(Node::Block { stmts, .. }) => leaves(stmts, false),
        Some(Node::If {
            then_branch,
            else_branch,
            ..
        }) => {
            leaves(then_branch, false)
                || (else_branch.as_ref()).is_some_and(|other| leaves(other, false))
        }
        Some(_) => true,
    }
}
