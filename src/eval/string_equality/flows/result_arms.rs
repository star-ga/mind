// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The variant constructors among the last values of a result (see [`super`]).

use crate::ast::Node;

use super::super::facts::Decls;

impl Decls {
    /// The variant constructors among the last values of `value`. The fact of an `if` or a
    /// `match` that also gives a number loses them, so a result is checked arm by arm.
    pub(super) fn constructed<'n>(&self, value: &'n Node, found: &mut Vec<&'n Node>) {
        match value {
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => {
                for last in [then_branch, other].into_iter().filter_map(|b| b.last()) {
                    self.constructed(last, found);
                }
            }
            Node::Block { stmts, .. } => {
                if let Some(last) = stmts.last() {
                    self.constructed(last, found);
                }
            }
            Node::Match { arms, .. } => {
                for arm in arms {
                    self.constructed(&arm.body, found);
                }
            }
            Node::Paren(inner, _) => self.constructed(inner, found),
            Node::Call { callee, .. } if self.builds_variant(callee) => found.push(value),
            _ => {}
        }
    }

    /// A variant with a value of an enum of this module: the constructors that the lowering
    /// refuses as the result of a bare number (`lower::enum_handle_in_scalar_return`).
    fn builds_variant(&self, callee: &str) -> bool {
        callee.rsplit_once("::").is_some_and(|(owner, name)| {
            let mut variants = self.enums.get(owner).into_iter().flatten();
            variants.any(|v| v.name == name && !v.payload.is_empty())
        })
    }
}
