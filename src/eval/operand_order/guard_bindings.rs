// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A match guard that assigns a name of its own pattern, where the arm reads that name.
//!
//! Both engines run a guard on a fixed view of the variables, and the arm binds the pattern
//! again: `Some(k) if { k = k + 1; k } == 6 => k` gave the old `k`. A guard that only computes
//! and assigns names of its pattern runs again in front of the body, so the arm reads what it
//! assigned. A guard that does more is refused.

use super::assigned::{self, Of};
use super::match_names::{mentions, names};
use crate::ast::{MatchArm, Module, Node, Span};
use crate::eval::closures::node_children_mut;
use crate::type_checker::nerve_walk;

/// The names of its own pattern that the guard of `arm` assigns and the body reads.
pub(in crate::eval) fn lost(arm: &MatchArm) -> Vec<String> {
    let Some(guard) = &arm.guard else {
        return Vec::new();
    };
    let written = assigned::in_node(guard, Of::Variable);
    let mut lost = names(&arm.pattern);
    lost.retain(|name| written.contains(name) && mentions(&arm.body, name));
    lost
}

/// Does a second run of the guard of `arm` give the same, with no effect outside the arm?
pub(in crate::eval) fn replays(arm: &MatchArm) -> bool {
    let own = names(&arm.pattern);
    let more = |node: &Node| match node {
        Node::Assign { name, .. } => !own.contains(name),
        Node::Lit(..)
        | Node::Paren(..)
        | Node::Neg { .. }
        | Node::Binary { .. }
        | Node::Bitwise { .. }
        | Node::As { .. }
        | Node::FieldAccess { .. }
        | Node::IndexAccess { .. }
        | Node::Block { .. } => false,
        _ => true,
    };
    arm.guard.iter().all(|guard| !nerve_walk::any(guard, &more))
}

/// The module with each such guard written again in front of its body; `None` when no arm
/// needs it.
pub(super) fn replay(module: &Module) -> Option<Module> {
    let needed = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().any(|a| !lost(a).is_empty() && replays(a)),
        _ => false,
    };
    let any = |item: &Node| nerve_walk::any(item, &needed);
    if !module.items.iter().any(any) {
        return None;
    }
    let mut out = module.clone();
    out.items.iter_mut().for_each(write_again);
    Some(out)
}

fn write_again(node: &mut Node) {
    if let Node::FnDef(fd, _) = node {
        fd.body.iter_mut().for_each(write_again);
        return;
    }
    if let Node::Match { arms, .. } = node {
        for arm in arms {
            if !lost(arm).is_empty() && replays(arm) {
                let span = arm.body.span();
                let guard = arm.guard.clone().expect("a lost name has a guard");
                let stmts = vec![guard, arm.body.clone()];
                arm.body = Node::Block { stmts, span };
            }
        }
    }
    node_children_mut(node).into_iter().for_each(write_again);
}

/// Each such name, with the position of its guard.
pub(crate) fn assigned_and_read(module: &Module) -> Vec<(String, Span)> {
    let mut found = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Match { arms, .. } = node else {
                return;
            };
            for arm in arms.iter().filter(|arm| !replays(arm)) {
                if let Some(guard) = &arm.guard {
                    found.extend(lost(arm).into_iter().map(|name| (name, guard.span())));
                }
            }
        });
    }
    found
}
