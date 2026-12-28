// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a cast. The cast of an enum value reads the number of its variant (`enum_number`).

use super::enum_number::gives_number;
use super::ty::{Int, Ty, int_of, is_float, through_ref};
use super::{Engine, Typer};
use crate::ast::Node;

impl Typer<'_> {
    pub(super) fn cast_expr(&mut self, node: &mut Node) -> Ty {
        let Node::As { expr, ty, .. } = node else {
            return Ty::No;
        };
        let from = through_ref(self.whole(expr));
        let to = self.decls.resolve(ty);
        if is_float(&to) {
            self.float_cast(expr, &to);
        }
        // The evaluator reads no alias.
        if self.engine == Engine::Evaluator && *ty != to {
            *ty = to.clone();
            self.changed = true;
        }
        if from.int() == Some(Int::U64) && is_float(&to) {
            self.show_unsigned(expr);
        }
        let all = self.numbers(&from);
        let written = self.engine != Engine::Updates && !gives_number(expr);
        if written && !all.is_empty() && int_of(&to).is_some() {
            self.read_number(expr, all);
        }
        Ty::Is(to)
    }
}
