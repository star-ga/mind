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
        let Node::As { expr, ty, span } = node else {
            return Ty::No;
        };
        let to = self.decls.resolve(ty);
        // A cast that the pass wrote stands at the place of its value.
        if int_of(&to).is_some() && *span != expr.span() {
            self.whole_count(expr);
        }
        let from = through_ref(self.whole(expr));
        if is_float(&to) {
            self.float_cast(expr, &to);
        }
        self.truth_place(expr, &to);
        // The evaluator reads no alias.
        if self.engine == Engine::Evaluator && *ty != to {
            *ty = to.clone();
            self.changed = true;
        }
        if from.int() == Some(Int::U64) && is_float(&to) {
            self.show_unsigned(expr);
        }
        // A cast that the pass wrote stands at the place of its value.
        if let Some(int) = int_of(&to).filter(|_| *span != expr.span()) {
            self.mixed.types.placed(expr, int.bits(), true);
            self.unheld_cut(expr, int);
        }
        let all = self.numbers(&from);
        let written = self.engine != Engine::Updates && !gives_number(expr);
        if written && !all.is_empty() && int_of(&to).is_some() {
            self.read_number(expr, all);
        }
        Ty::Is(to)
    }
}
