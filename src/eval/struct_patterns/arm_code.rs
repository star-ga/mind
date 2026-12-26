// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The code of one arm: a name of the pattern is one binding, for the guard and for the body.

use super::{Parts, Pass, Written};
use crate::ast::{MatchArm, Node, Span};
use crate::eval::operand_order::guard_bindings::{lost, replays};

/// A name for a field that is read before the guard starts with it.
const HELD: &str = "__mind_held_";

pub(super) struct ArmCode {
    /// What runs in front of the guard.
    pub(super) before: Vec<Node>,
    pub(super) guard: Option<Node>,
    pub(super) body: Vec<Node>,
    pub(super) span: Span,
}

impl Pass<'_> {
    /// The value of a name: its field, or what was read before the guard.
    pub(super) fn value_of(&mut self, whole: &str, way: &[String]) -> Node {
        match way {
            [held] if held.starts_with(HELD) => self.read(held, &[]),
            _ => self.read(whole, way),
        }
    }

    pub(super) fn arm_code(
        &mut self,
        parts: Parts,
        whole: &str,
        arm: &MatchArm,
    ) -> Written<ArmCode> {
        let Parts { mut names, tests } = parts;
        let pure = replays(arm);
        let lost = lost(arm);
        if let (false, Some(name)) = (pure, lost.first()) {
            return Err((
                "E2320",
                format!(
                    "match guard assigns `{name}`, a name that its own pattern binds, and the arm \
                     reads `{name}`: bind a new local in the guard (`let next = ...;`) and compute \
                     the value again in the arm body"
                ),
            ));
        }
        // A guard that does more than compute may change the record.
        let mut before = Vec::new();
        if !pure {
            for (name, way) in &mut names {
                let held = format!("{HELD}{}_{}_{name}", self.matches, arm.span.start());
                let value = self.read(whole, way);
                before.push(self.bind(&held, None, value));
                *way = vec![held];
            }
        }
        let own = arm.guard.as_ref().filter(|_| !lost.is_empty());
        let mut body = self.with_names(&names, whole, &arm.body);
        // The guard runs again in front of the body, which reads what it assigned.
        body.splice(names.len()..names.len(), own.cloned());
        let guard = self.condition(&tests, whole, arm.guard.as_ref());
        let guard = guard.map(|guard| Node::Block {
            stmts: self.with_names(&names, whole, &guard),
            span: guard.span(),
        });
        let span = arm.span;
        Ok(ArmCode {
            before,
            guard,
            body,
            span,
        })
    }
}
