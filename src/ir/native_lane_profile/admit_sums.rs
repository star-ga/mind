// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The forms that read an `Option` or a `Result` (`sums.rs`): a method, a `match` and a `?`. Any
//! other value in front of one keeps the refusal of the form.

use super::super::sums::{self, Payload};
use super::super::types::{Check, Ty, reject, unify};
use super::super::{alloc_size, arrays, names};
use super::Source;
use crate::ast::{MatchArm, Node, Pattern};
use crate::eval::sum_methods::is_sum_method;
use std::collections::BTreeMap;

type Env = BTreeMap<String, Ty>;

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
                    Ty::Sum(of) => self.arms(of, arms, env),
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

    /// The arms of a `match` on a sum. Each one is a block of its own, as the branch of an `if`.
    fn arms(&mut self, of: [Payload; 2], arms: &[MatchArm], env: &Env) -> Check<Ty> {
        let mut joined = Ty::Never;
        let mut value = true;
        for arm in arms {
            let at = arm.span.start();
            let refused = || reject("lane.source.match").map_err(|r| r.located(at));
            let mut local = env.clone();
            if arm.guard.is_some() {
                return refused();
            }
            match sums::variant(&arm.pattern) {
                Some((variant, name)) => {
                    let Some(payload) = sums::payload(of, variant, name.is_some()) else {
                        return refused();
                    };
                    if let Some(Pattern::Ident(name)) = name {
                        local.insert(name.clone(), payload.ty());
                        arrays::shadow(name, &mut local);
                        alloc_size::forget(name, &mut local);
                    }
                }
                None if arm.pattern == Pattern::Wildcard => {}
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
