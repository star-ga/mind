// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The forms that read an `Option` or a `Result` (`sums.rs`): a method, a `match` and a `?`, and
//! the `match` on a number. Any other value in front of one keeps the refusal of the form.

use super::super::sums::{self, Payload};
use super::super::types::{Check, Ty, reject, unify};
use super::super::{alloc_size, arrays, names};
use super::Source;
use crate::ast::{Literal, MatchArm, Node, Pattern};
use crate::eval::sum_methods::is_sum_method;
use std::collections::BTreeMap;

type Env = BTreeMap<String, Ty>;

/// A number that stands as it is in the text: the compiler reads no minus in a pattern.
fn number(pattern: &Pattern) -> bool {
    matches!(pattern, Pattern::Literal(Literal::Int(0..)))
}

/// Is `body` a way out that stands behind the arrow without braces?
fn leaves(body: &Node) -> bool {
    matches!(
        body,
        Node::Return { .. } | Node::Break { .. } | Node::Continue { .. }
    )
}

impl Source<'_> {
    pub(super) fn sum_form(&mut self, node: &Node, env: &mut Env) -> Check<Ty> {
        let refused = || reject(names::source(node));
        match node {
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if is_sum_method(method) => {
                let Ty::Sum(of) = self.node(receiver, env)? else {
                    return refused();
                };
                let types: Check<Vec<_>> = args.iter().map(|a| self.node(a, env)).collect();
                sums::method(of, method, &types?)
            }
            Node::Match {
                scrutinee, arms, ..
            } if arms.iter().any(|arm| sums::variant(&arm.pattern).is_some()) => {
                match self.node(scrutinee, env)? {
                    Ty::Sum(of) => self.arms(Some(of), arms, env),
                    _ => refused(),
                }
            }
            // `_` gives the value for each other number, so it stands at the end.
            Node::Match {
                scrutinee, arms, ..
            } if arms.iter().any(|arm| number(&arm.pattern))
                && arms
                    .last()
                    .is_some_and(|arm| arm.pattern == Pattern::Wildcard) =>
            {
                match self.node(scrutinee, env)? {
                    Ty::I64 => self.arms(None, arms, env),
                    _ => refused(),
                }
            }
            Node::Try { inner, .. } => {
                let (Ty::Sum(of), Ty::Sum(result)) = (self.node(inner, env)?, self.result) else {
                    return refused();
                };
                if !sums::hands_on(of, result) {
                    return reject("lane.type.mismatch");
                }
                Ok(of[0].ty())
            }
            _ => refused(),
        }
    }

    /// The arms of a `match` on a sum, or on a number. Each one is a block of its own, as the branch
    /// of an `if`.
    fn arms(&mut self, of: Option<[Payload; 2]>, arms: &[MatchArm], env: &Env) -> Check<Ty> {
        let mut joined = Ty::Never;
        let mut value = true;
        for (i, arm) in arms.iter().enumerate() {
            let at = arm.span.start();
            let refused = || reject("lane.source.match").map_err(|r| r.located(at));
            let mut local = env.clone();
            if arm.guard.is_some() {
                return refused();
            }
            // The compiler takes a way out of the arm in braces only, and gives no reason: the
            // refusal stands at the `match`.
            if self.callees.records.behind_refusal && leaves(&arm.body) {
                return reject("lane.source.match");
            }
            match sums::variant(&arm.pattern) {
                Some((variant, name)) => {
                    let payload = of.and_then(|of| sums::payload(of, variant, name.is_some()));
                    let Some(payload) = payload else {
                        return refused();
                    };
                    if let Some(Pattern::Ident(name)) = name {
                        local.insert(name.clone(), payload.ty());
                        arrays::shadow(name, &mut local);
                        alloc_size::forget(name, &mut local);
                    }
                }
                None if arm.pattern == Pattern::Wildcard && i + 1 == arms.len() => {}
                None if of.is_none() && number(&arm.pattern) => {}
                None => return refused(),
            }
            let ty = match &arm.body {
                Node::Block { stmts, .. } => self.block(stmts, &mut local)?,
                // Behind an arrow the parser reads `print(x)` as a call.
                Node::Call { callee, args, .. }
                    if callee == "print" && self.callees.lookup(callee).is_empty() =>
                {
                    self.print_statement(args, &mut local)?
                }
                body => self.node(body, &mut local)?,
            };
            value &= ty != Ty::Unit;
            if value {
                joined = unify(joined, ty)?;
            }
        }
        Ok(if value { joined } else { Ty::Unit })
    }
}
