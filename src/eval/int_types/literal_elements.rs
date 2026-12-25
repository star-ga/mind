// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal with a computed element is a record. A read of it takes the width and the sign of an
//! element from the written type alone, so a `let` without one gets it written here. So does a name
//! for a row of unsigned 64-bit elements.

use super::ty::{Int, Ty, element};
use super::{Engine, Typer, above_i64};
use crate::ast::{Node, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;

impl Typer<'_> {
    /// Does `let x = value`, whose type is `ty`, need that type written? Each element has the
    /// integer type of the literal, or is a written number that the type holds: with a signed
    /// value beside an unsigned one no one type reads both.
    pub(super) fn writes_elements(&mut self, value: &Node, ty: &Ty) -> bool {
        let elements = match value {
            Node::ArrayLit { elements, .. } => elements,
            Node::IndexAccess { .. } => {
                let list = matches!(ty, Ty::Is(TypeAnn::Generic { name, .. }) if name == "array");
                let unsigned = element(ty.clone()).int() == Some(Int::U64);
                return self.engine == Engine::Lowering && list && unsigned;
            }
            _ => return false,
        };
        let computed = |e: &Node| crate::opt::fold::const_int(e).is_none();
        if self.engine != Engine::Lowering || !elements.iter().any(computed) {
            return false;
        }
        let int = element(ty.clone()).int();
        let width = match int {
            Some(Int::U64) => None,
            Some(Int::Narrow(kind)) => Some(kind),
            _ => return false,
        };
        let written = |e: &Node| crate::opt::fold::const_int(e).or_else(|| self.number(e));
        let numbers: Vec<Option<i64>> = elements.iter().map(written).collect();
        elements
            .iter()
            .zip(numbers)
            .all(|(e, number)| match number {
                // A number over the largest `i64` is a `u64` by itself; it is no negative one.
                _ if above_i64(e) => width.is_none(),
                Some(n) => n >= 0 && width.is_none_or(|kind| apply_narrow_kind(n, kind) == n),
                // A shift or a bit operation of numbers has no type of its own: a `u64` holds it.
                None => {
                    let of = self.expr(&mut e.clone());
                    let open = of == Ty::Lit && !matches!(e, Node::Neg { .. });
                    of.int() == int || open && width.is_none()
                }
            })
    }
}
