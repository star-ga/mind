// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `print` statement of the source walk (moved out of `admit.rs` whole).

use super::Source;
use crate::ast::{Literal, Node};
use crate::ir::native_lane_profile::types::{Check, Ty, reject};
use std::collections::BTreeMap;

impl Source<'_> {
    /// `print(a, b, ..)`: each argument is a string literal, an i64 or a bool
    /// (examples/mindc_mind/nb_print.mind writes the same bytes as the MLIR
    /// runtime). The native code evaluates every argument before its first
    /// write, MLIR prints each one after its own evaluation, so an argument
    /// after the first must have no effect: a literal, a name, `-` of one.
    /// The runtime helper names must not have a user or extern definition.
    pub(super) fn print_statement(
        &mut self,
        args: &[Node],
        env: &mut BTreeMap<String, Ty>,
    ) -> Check<Ty> {
        if !self.callees.print {
            return reject("lane.source.print");
        }
        let helpers = ["printI64", "printNewline", "print_bytes"];
        if helpers
            .iter()
            .any(|n| self.callees.user.contains_key(*n) || self.callees.externs.contains_key(*n))
        {
            return reject("lane.source.print_collision");
        }
        fn effect_free(node: &Node) -> bool {
            match node {
                Node::Lit(Literal::Int(_) | Literal::Str(_) | Literal::Ident(_), _) => true,
                Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => effect_free(inner),
                _ => false,
            }
        }
        for (i, arg) in args.iter().enumerate() {
            let checked = if i > 0 && !effect_free(arg) {
                reject("lane.source.print_order")
            } else {
                match self.node(arg, env)? {
                    Ty::I64 | Ty::Bool => Ok(()),
                    _ => reject("lane.source.print_argument"),
                }
            };
            checked.map_err(|r| r.located(arg.span().start()))?;
        }
        Ok(Ty::Unit)
    }
}
