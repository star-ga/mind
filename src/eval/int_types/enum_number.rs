// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The number of an enum value, which is not its tag.

use super::{Engine, Numbers, Typer};
use crate::ast::{Literal, MatchArm, Node, Pattern};

/// The last name in the `match` of [`Typer::read_number`]: no program can write it.
const NUMBER: &str = "$number";

/// Is `node` the number of an enum value already? A value that is typed again has it one time.
pub(super) fn gives_number(node: &Node) -> bool {
    matches!(node, Node::Match { arms, .. }
        if matches!(arms.last(), Some(MatchArm { pattern: Pattern::Ident(name), .. }) if name == NUMBER))
}

impl Typer<'_> {
    /// The cast of an enum value reads the number of its variant and not the tag: `e as i64` runs
    /// as `(match e { E::A => 7, E::B => 8, }) as i64`.
    pub(super) fn read_number(&mut self, expr: &mut Node, mut all: Numbers) {
        let span = expr.span();
        if self.engine == Engine::Evaluator {
            // Its value has no tag. Two enums of one name with other numbers: the cast stops.
            all.retain(|path, (_, number)| crate::eval::enum_cmp::one_number(path, *number));
        }
        let arm = |(path, (tag, number))| {
            let args = Vec::new();
            let pattern = match self.engine {
                Engine::Lowering | Engine::Updates => Pattern::Literal(Literal::Int(tag)),
                Engine::Evaluator => Pattern::EnumVariant { path, args },
            };
            (pattern, Literal::Int(number))
        };
        // No value has another tag: this arm makes the `match` complete.
        let rest = NUMBER.to_string();
        let rest = (Pattern::Ident(rest.clone()), Literal::Ident(rest));
        let arms = all.into_iter().map(arm).chain([rest]);
        let arms = arms.map(|(pattern, body)| MatchArm {
            pattern,
            guard: None,
            body: Node::Lit(body, span),
            span,
        });
        let value = std::mem::replace(expr, Node::Lit(Literal::Int(0), span));
        *expr = Node::Match {
            scrutinee: Box::new(value),
            arms: arms.collect(),
            span,
        };
        self.changed = true;
    }
}
