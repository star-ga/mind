// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The path of a value that gives the part which its place does not take.

use crate::ast::Node;

use super::super::facts::{Decls, Env, Fact};

impl Decls {
    /// The value of the first path of `value` with the fact `fact` of all of them, for the place
    /// of a report; `value` itself where no path can be told.
    pub(in super::super) fn holder<'n>(&self, value: &'n Node, fact: &Fact, env: &Env) -> &'n Node {
        let ends: Vec<&Node> = match value {
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => then_branch.last().into_iter().chain(other.last()).collect(),
            Node::Block { stmts, .. } => stmts.last().into_iter().collect(),
            Node::Match { arms, .. } => arms.iter().map(|arm| &arm.body).collect(),
            Node::Paren(inner, _) => vec![inner],
            _ => return value,
        };
        let mut ends = ends.into_iter();
        let end = ends.find(|end| self.value_fact(end, env) == *fact);
        end.map_or(value, |end| self.holder(end, fact, env))
    }
}
