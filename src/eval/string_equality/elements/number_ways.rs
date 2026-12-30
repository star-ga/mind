// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value that is an enum value with parts on one way and a number on another one. It is no number
//! from release 0.11 on. Release 0.10 takes it for the number, with a warning, where the source shows
//! that the way of the number runs. On the other way it is an address, which differs from run to run,
//! so every other such value is refused.

use crate::ast::{BinOp, Literal, Node, Pattern};
use crate::opt::fold::const_int;

use super::super::borders::{named, refused};
use super::super::facts::{Decls, Env, Fact, site};
use super::super::{Refused, RefusedKind, Soon};
use super::written;

/// The one switch of such a value: `true` refuses it at an operator, at a place of a number and at
/// a `print`, as release 0.11 does.
const NUMBER_WAY_IS_REFUSED: bool = false;

/// The way that `node`, an `if` or a `match` of a written number, surely takes; `None` where only the
/// run knows it.
fn way(node: &Node) -> Option<&Node> {
    match written(node) {
        Node::Block { stmts, .. } => way(stmts.last()?),
        Node::If {
            cond,
            then_branch,
            else_branch: Some(other),
            ..
        } => {
            let Node::Binary {
                op, left, right, ..
            } = written(cond)
            else {
                return None;
            };
            let (left, right) = (const_int(left)?, const_int(right)?);
            let holds = match op {
                BinOp::Eq => left == right,
                BinOp::Ne => left != right,
                _ => return None,
            };
            way(if holds { then_branch } else { other }.last()?)
        }
        Node::Match {
            scrutinee, arms, ..
        } => {
            let of = const_int(scrutinee)?;
            let mut arms = arms.iter();
            let arm = arms.find(|arm| match &arm.pattern {
                Pattern::Literal(Literal::Int(value)) => *value == of,
                _ => true,
            });
            way(&arm.filter(|arm| arm.guard.is_none())?.body)
        }
        Node::If { .. } => None,
        node => Some(node),
    }
}

impl Decls {
    /// The fact of `node` for a question. `value_fact` notes a list too, as one that std reads.
    fn asked(&self, node: &Node, env: &Env) -> Fact {
        self.fact_at(node, env, 0)
    }

    /// Is `node`, an enum value with parts by its ways, surely a number? A name is one where the last
    /// store before `node` surely runs and gives a number.
    pub(in super::super) fn number_on_a_way(&self, node: &Node, env: &Env) -> bool {
        if NUMBER_WAY_IS_REFUSED || !matches!(self.asked(node, env), Fact::Boxed(_)) {
            return false;
        }
        if let Node::Lit(Literal::Ident(name), span) = written(node) {
            let site = env.get(name).and_then(|bound| bound.site);
            let Some((site, false)) = site else {
                return false;
            };
            let stores = &self.contradicted.number_ways;
            let mut before = stores.range((site, 0, false)..=(site, span.start(), true));
            return before.next_back().is_some_and(|(_, _, number)| *number);
        }
        way(node).is_some_and(|way| self.asked(way, env).is_number())
    }

    /// Note the statement `at` of `stmts` where it stores a number into a local of this list.
    pub(super) fn note_number(&self, stmts: &[Node], at: usize, env: &Env) {
        let Node::Assign { name, value, .. } = &stmts[at] else {
            return;
        };
        let bound = env.get(name);
        let start = bound.filter(|bound| matches!(bound.fact, Fact::Boxed(_)));
        let Some((of, false)) = start.and_then(|bound| bound.site) else {
            return;
        };
        let here = |stmt: &Node| matches!(stmt, Node::Let { name, .. } if site(name) == of);
        if stmts[..at].iter().any(here) && self.asked(value, env).is_number() {
            let mut numbers = self.sure_numbers.borrow_mut();
            numbers.insert((of, value.span().end(), true));
        }
    }

    /// The warning for `node`, which stands where a number is wanted; `symbol`: at that operator.
    pub(in super::super) fn number_way(
        &self,
        node: &Node,
        symbol: &'static str,
        env: &Env,
    ) -> Option<Refused> {
        if !self.number_on_a_way(node, env) {
            return None;
        }
        let name = named(&self.asked(node, env))?;
        let kind = RefusedKind::Soon(Soon::NumberWay(symbol));
        Some(refused(kind, node.span(), name))
    }
}
