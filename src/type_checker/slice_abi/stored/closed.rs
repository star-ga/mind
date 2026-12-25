// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The statement that `opt::collapse` puts in the place of a marked loop.

use super::types::Ty;
use super::{Stores, Want};
use crate::ast::{BinOp, Literal, Node};

impl Stores<'_> {
    /// `if LO < HI { .. }` for `for i in LO..HI { acc = acc op x }`. The pass makes the count of
    /// the turns with 64 bits, and the source stores no such value: the type of `x` decides, as in
    /// the loop without the mark.
    pub(super) fn closed_loop(&mut self, cond: &Node, stmts: &[Node]) {
        let Node::Binary { left, right, .. } = cond else {
            return;
        };
        let turn = self.node(left, None).arith(self.node(right, None), true);
        let Some(Node::Assign { name, value, .. }) = stmts.last() else {
            return;
        };
        let x = match (&stmts[0], &**value) {
            // `let base: i64 = x`, and the last statement is `acc = acc * pow`.
            (Node::Let { value: factor, .. }, _) => self.node(factor, None),
            // `acc = acc + (A * sum + B * count)`: `x` is `A * i + B`.
            (_, Node::Binary { right: all, .. }) => self.affine(all, turn.counted()),
            _ => return,
        };
        let target = self.bound(name).filter(|bound| bound.written);
        if let Some(Ty::Is(ty)) = target.map(|bound| bound.ty.clone()) {
            let found = Ty::Is(ty.clone()).arith(x, true);
            let place = "a variable";
            self.fit(value, found, Some(Want { ty: &ty, place }));
        }
    }

    /// The type of `A * i + B`, for an `i` of the type `turn`.
    fn affine(&mut self, all: &Node, turn: Ty) -> Ty {
        let Node::Binary { left, right, .. } = all else {
            return Ty::Unknown;
        };
        let (Node::Binary { left: a, .. }, Node::Binary { left: b, .. }) = (&**left, &**right)
        else {
            return Ty::Unknown;
        };
        let (factor, term) = (self.node(a, None), self.node(b, None));
        if is_zero(a) {
            return term;
        }
        factor.arith(turn, true).arith(term, true)
    }
}

/// Whether the pass made the factor 0, because `x` does not read the variable of the loop.
fn is_zero(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_zero(inner),
        Node::Binary {
            op, left, right, ..
        } => match op {
            BinOp::Mul => is_zero(left) || is_zero(right),
            _ => is_zero(left) && is_zero(right),
        },
        _ => matches!(node, Node::Lit(Literal::Int(0), _)),
    }
}
