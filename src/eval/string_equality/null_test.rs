// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An `Option` and a `Result` are records, so `!o` and `o == 0` do not see `None`: E2005, as for
//! the other operators on them. A place that declares one and got another value may hold the null,
//! and there the test stays.

use super::borders::{named, operator, refused};
use super::facts::{Decls, Env, Fact};
use super::kinds::By;
use super::parts::text;
use super::slots::is_null;
use super::{Refused, RefusedKind};
use crate::ast::{Literal, MatchArm, Node};

/// Is `node` an `if`, a `while` or an `assert` whose condition is not a written `true` or `false`, which
/// the parser keeps as 1 or 0? A condition is a place of a number (see `borders`), also in a module with
/// no operator and no type of its own.
pub(super) fn is_condition(node: &Node) -> bool {
    match node {
        Node::If { cond, .. } | Node::While { cond, .. } | Node::Assert { cond, .. } => {
            !matches!(**cond, Node::Lit(Literal::Int(0 | 1), _))
        }
        _ => false,
    }
}

impl Decls {
    /// Record the condition `cond` when its value is no number and no truth.
    pub(super) fn condition(&self, cond: &Node, env: &Env) {
        let cond = super::elements::written(cond);
        let fact = self.value_fact(cond, env);
        self.truth(cond, &fact);
        // The null reaches no value that the source shows to be built.
        let null = self.may_be_null(&fact) && !self.shown_record(cond);
        if self.is_truth(&fact, i64::MAX) || null {
            return;
        }
        // An address is true for each value, and release 0.10 runs the program so: a warning.
        if let Some(what) = super::addresses::held(&fact) {
            let found = format!("a number, and this is {what}");
            return self.report(refused(RefusedKind::ReadAs(false), cond.span(), found));
        }
        self.place(&Fact::NUMBER, &fact, cond, env);
    }

    /// May the `Option` or `Result` with `fact` be the null handle? A place that declares one and got
    /// another value may hold it, and so may the value of one path: there the test for the null
    /// stays, as a condition and as `!o` and `o == 0`.
    fn may_be_null(&self, fact: &Fact) -> bool {
        matches!(fact, Fact::Sum(..))
            && (fact.by() >= By::Path || self.contradicted.unfit.contains(&text(fact)))
    }

    /// The guard of `arm` is a condition too; the names of the pattern stand in it.
    pub(super) fn guard(&self, arm: &MatchArm, matched: Fact, env: &Env) {
        if let Some(guard) = &arm.guard {
            let mut env = env.clone();
            self.bind_pattern(&arm.pattern, matched, &mut env);
            self.condition(guard, &env);
        }
    }

    /// The refusal of the operator `node`, or of the field or the printed value that it reads.
    pub(super) fn on_operands(&self, node: &Node, env: &Env) -> Option<Refused> {
        self.null_test(node, env)
            .or_else(|| self.operator(node, env))
            .or_else(|| self.unseen_read(node, env))
    }

    /// The refusal of `node` when it asks an `Option` or a `Result` for the null.
    fn null_test(&self, node: &Node, env: &Env) -> Option<Refused> {
        let (symbol, span, operands) = operator(node)?;
        let asks = match symbol {
            "!" => true,
            "==" | "!=" => operands.iter().flatten().any(|operand| is_null(operand)),
            _ => false,
        };
        if !asks || self.table_result(node, env).is_some() {
            return None;
        }
        let mut facts = operands
            .into_iter()
            .flatten()
            .map(|operand| self.value_fact(operand, env));
        let sum = facts.find(|fact| matches!(fact, Fact::Sum(..)) && !self.may_be_null(fact))?;
        let name = named(&sum)?;
        Some(refused(RefusedKind::Operator(symbol, false), span, name))
    }
}
