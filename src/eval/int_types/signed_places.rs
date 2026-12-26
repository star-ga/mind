// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One more place where a signed number meets a `u64`: the range of a loop. It answers for the
//! numbers, as a comparison does (`mixed`).

use std::cmp::Ordering;

use super::Typer;
use super::mixed::{bound, is_signed, written};
use super::ty::{Int, Ty, above_i64, through_ref};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};

impl Typer<'_> {
    /// The range of a loop with a `u64` bound and a signed one runs the turns of the two numbers.
    /// With a signed start the variable is an `i64`; with a `u64` start it stays a `u64`. A signed
    /// side that is a known number of at least 0 changes nothing.
    pub(super) fn mixed_range(
        &mut self,
        start: &mut Node,
        from: &Ty,
        end: &mut Node,
        to: &Ty,
    ) -> Option<Ty> {
        let unsigned = |node: &Node, ty: &Ty| {
            through_ref(ty.clone()).int() == Some(Int::U64) || (*ty == Ty::Lit && above_i64(node))
        };
        let signed = |node: &Node, ty: &Ty| {
            let is = is_signed(&through_ref(ty.clone()))
                || (*ty == Ty::Lit && written(node) == Some(Ordering::Less));
            is && !above_i64(node) && !self.number(node).is_some_and(|n| n >= 0)
        };
        let signed_start = signed(start, from) && unsigned(end, to);
        if !signed_start && !(unsigned(start, from) && signed(end, to)) {
            return None;
        }
        let span = end.span();
        self.mixed.names += 1;
        let name = format!("__mind_range_{}", self.mixed.names);
        let read = || Node::Lit(Literal::Ident(name.clone()), span);
        let number = |n: i64| Node::Lit(Literal::Int(n), span);
        let value = std::mem::replace(end, number(0));
        // The end as an `i64`: below 0 it is a signed number below 0, or a `u64` above `i64::MAX`.
        let (below, rest, ty) = match signed_start {
            true => (number(i64::MAX), read(), TypeAnn::ScalarI64),
            false => {
                // The sign of `start` decides how the loop compares.
                self.show_unsigned(start);
                let ty = TypeAnn::Named("u64".to_string());
                (number(0), cast(read(), ty.clone(), span), ty)
            }
        };
        let capped = Node::If {
            cond: Box::new(Node::Binary {
                op: BinOp::Lt,
                left: Box::new(read()),
                right: Box::new(number(0)),
                span,
            }),
            then_branch: vec![below],
            else_branch: Some(vec![rest]),
            span,
        };
        *end = bound(
            Box::new(cast(value, TypeAnn::ScalarI64, span)),
            name,
            capped,
            span,
        );
        self.changed = true;
        Some(Ty::Is(ty))
    }
}

fn cast(value: Node, ty: TypeAnn, span: Span) -> Node {
    Node::As {
        expr: Box::new(value),
        ty,
        span,
    }
}
