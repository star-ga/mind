// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of a guarded `match` arm end with the arm, in lowering.
//!
//! The lowering writes the arms as nested `if`s, with a `let` for the names of a pattern. A false
//! guard falls to the next arm inside that `let`, so `match v { b if v > 9 => 1, _ => b }` read
//! the `b` of the first arm in the second one: a silent wrong value. When a later arm (or the
//! scrutinee, which each arm reads again) has such a name, the pattern binds another name, and
//! the guard and the body of its own arm bind the written one.

use crate::ast::{Literal, MatchArm, Module, Node, Pattern, Span};
use crate::eval::closures::{node_children_mut, node_children_ref};

/// The module with these names apart; `None` when no arm needs it.
pub(in crate::eval) fn normalize(module: &Module) -> Option<Module> {
    let guarded = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().any(|arm| arm.guard.is_some()),
        _ => false,
    };
    let any = |item: &Node| crate::type_checker::nerve_walk::any(item, &guarded);
    if !module.items.iter().any(any) {
        return None;
    }
    let mut out = module.clone();
    let mut changed = false;
    for item in &mut out.items {
        walk(item, &mut changed);
    }
    changed.then_some(out)
}

fn walk(node: &mut Node, changed: &mut bool) {
    if let Node::FnDef(fd, _) = node {
        fd.body.iter_mut().for_each(|stmt| walk(stmt, changed));
        return;
    }
    if let Node::Match {
        scrutinee, arms, ..
    } = node
    {
        for at in 0..arms.len() {
            let (above, later) = arms.split_at_mut(at + 1);
            let arm = &mut above[at];
            if arm.guard.is_none() || later.is_empty() {
                continue;
            }
            let read = |name: &str| {
                let free = |arm: &MatchArm| {
                    !names(&arm.pattern).iter().any(|own| own == name)
                        && (mentions(&arm.body, name)
                            || arm.guard.iter().any(|guard| mentions(guard, name)))
                };
                let plain =
                    matches!(&**scrutinee, Node::Lit(Literal::Ident(own), _) if own == name);
                later.iter().any(free) || (!plain && mentions(scrutinee, name))
            };
            let apart: Vec<String> = names(&arm.pattern)
                .into_iter()
                .filter(|name| read(name))
                .collect();
            for name in &apart {
                set_apart(arm, name);
                *changed = true;
            }
        }
    }
    for child in node_children_mut(node) {
        walk(child, changed);
    }
}

/// Does an arm give a payload the name of the value that is matched, and is that value read
/// again afterwards? A later slot is loaded from it, and a false guard goes on to the next
/// test. The value must then be evaluated once, into a name of its own.
pub(in crate::eval) fn scrutinee_rebound(scrutinee: &Node, arms: &[MatchArm]) -> bool {
    arms.iter().enumerate().any(|(at, arm)| {
        // The slots in the order of the loads; `None` when the pattern does not tell it.
        let (slots, ordered): (Vec<Vec<String>>, bool) = match &arm.pattern {
            Pattern::EnumVariant { args, .. } => (args.iter().map(names).collect(), true),
            Pattern::EnumStruct { fields, .. } => {
                (fields.iter().map(|(_, p)| names(p)).collect(), false)
            }
            _ => return false,
        };
        let bound = slots.iter().filter(|slot| !slot.is_empty()).count();
        let hit = |slot: &Vec<String>| slot.iter().any(|name| mentions(scrutinee, name));
        let loads_again = slots.iter().enumerate().any(|(i, slot)| {
            let after = !ordered || slots[i + 1..].iter().any(|next| !next.is_empty());
            hit(slot) && bound > 1 && after
        });
        let mut later = arms[at + 1..].iter();
        let falls = arm.guard.is_some() && later.any(|a| a.pattern != Pattern::Wildcard);
        loads_again || (falls && slots.iter().any(hit))
    })
}

pub(super) fn names(pattern: &Pattern) -> Vec<String> {
    match pattern {
        Pattern::Ident(name) => vec![name.clone()],
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().flat_map(names).collect()
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().flat_map(|(_, p)| names(p)).collect(),
        Pattern::Literal(_) | Pattern::Wildcard => Vec::new(),
    }
}

/// Does `node` read or assign a variable called `name`?
pub(super) fn mentions(node: &Node, name: &str) -> bool {
    match node {
        Node::Lit(Literal::Ident(own), _) if own == name => true,
        Node::Assign { name: own, .. } if own == name => true,
        _ => node_children_ref(node)
            .into_iter()
            .any(|child| mentions(child, name)),
    }
}

fn rename(pattern: &mut Pattern, from: &str, to: &str) {
    match pattern {
        Pattern::Ident(name) if name == from => *name = to.to_string(),
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter_mut().for_each(|part| rename(part, from, to));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter_mut().for_each(|(_, p)| rename(p, from, to));
        }
        _ => {}
    }
}

/// `n if g => b` as `m if { let n = m; g } => { let n = m; b }`, where `m` is `__mind_arm'n`.
fn set_apart(arm: &mut MatchArm, name: &str) {
    // No source can write the mark, so no name of the program is this one.
    let hidden = format!("__mind_arm'{name}");
    rename(&mut arm.pattern, name, &hidden);
    if let Some(guard) = &mut arm.guard {
        bind(guard, name, &hidden);
    }
    bind(&mut arm.body, name, &hidden);
}

fn bind(node: &mut Node, name: &str, hidden: &str) {
    let span = node.span();
    let own = Node::Let {
        name: name.to_string(),
        mutable: true,
        ann: None,
        value: Box::new(Node::Lit(Literal::Ident(hidden.to_string()), span)),
        span,
    };
    let code = std::mem::replace(node, Node::Lit(Literal::Int(0), Span::new(0, 0)));
    let mut stmts = vec![own];
    match code {
        Node::Block { stmts: rest, .. } => stmts.extend(rest),
        other => stmts.push(other),
    }
    *node = Node::Block { stmts, span };
}
