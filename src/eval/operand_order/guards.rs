// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A match guard that assigns an outer variable, as a value of its own before the match.
//!
//! Both engines run a guard on a fixed view of the variables. So `match v { k if { s = 5; k } == 1
//! => s, _ => 0 }` becomes `let g = match v { k => { s = 5; k } == 1, _ => false };` and then
//! `match v { k if g => s, _ => 0 }`. A guard before the last one that assigns moves out too, in
//! written order, and it runs only when no arm above it is taken.

use super::assigned::{self, Of};
use super::truth::truth;
use super::{Names, Order, needs};
use crate::ast::{Literal, MatchArm, Node, Pattern};

fn arm(pattern: &Pattern, guard: Option<Node>, body: Node) -> MatchArm {
    let span = body.span();
    MatchArm {
        pattern: pattern.clone(),
        guard,
        body,
        span,
    }
}

impl Order {
    /// Order the blocks in a condition that assigns nothing outside itself.
    pub(super) fn within(&mut self, node: &mut Node) {
        if needs(node) {
            self.inside(node);
        }
    }

    pub(super) fn guards(
        &mut self,
        scrutinee: &mut Node,
        arms: &mut [MatchArm],
        out: &mut Vec<Node>,
    ) {
        let assigned = |arm: &MatchArm| assigned::in_guard(arm, Of::VariableOrElement);
        let last = arms.iter().rposition(|arm| !assigned(arm).is_empty());
        // Each guard behind the last such one stays, and its own blocks are ordered.
        for arm in arms.iter_mut().skip(last.map_or(0, |last| last + 1)) {
            arm.guard.iter_mut().for_each(|guard| self.within(guard));
        }
        let Some(last) = last else {
            return;
        };
        let names: Names = arms.iter().flat_map(assigned).collect();
        self.lift(scrutinee, out);
        let fixed =
            matches!(scrutinee, Node::Lit(Literal::Ident(name), _) if !names.contains(name));
        if !fixed {
            self.name(scrutinee, out);
        }
        for at in 0..=last {
            let Some(guard) = arms[at].guard.take() else {
                continue;
            };
            let span = guard.span();
            let not = |above: &MatchArm| arm(&above.pattern, above.guard.clone(), truth(0, span));
            let mut tests: Vec<MatchArm> = arms[..at].iter().map(not).collect();
            tests.push(arm(&arms[at].pattern, None, guard));
            tests.push(arm(&Pattern::Wildcard, None, truth(0, span)));
            let mut holds = Node::Match {
                scrutinee: Box::new(scrutinee.clone()),
                arms: tests,
                span,
            };
            self.root(&mut holds, out);
            self.name(&mut holds, out);
            arms[at].guard = Some(holds);
        }
    }
}
