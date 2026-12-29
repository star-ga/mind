// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The types of the operators of the candidate lane profile.

use super::admit::Source;
use super::types::{Check, Ty, equal, reject, value};
use crate::ast::{self, Literal, Node};
use crate::ir::BinOp;
use std::collections::BTreeMap;

/// The type of an operand beside one of the type `other`: a literal that is not below zero is a
/// `u64` beside a `u64` (`(i as u64) <= 36861`).
pub(super) fn beside(node: &Node, own: Ty, other: Ty) -> Ty {
    match node {
        Node::Lit(Literal::Int(0..), _) if other == Ty::U64 => Ty::U64,
        _ => own,
    }
}
fn compares(op: &BinOp) -> bool {
    use BinOp::{Eq, Ge, Gt, Le, Lt, Ne};
    matches!(op, Eq | Ne | Lt | Le | Gt | Ge)
}

impl Source<'_> {
    /// The type of the operand `node` beside one of the type `other`: a comparison is a truth value
    /// beside a truth value (`minus != (q >= 2)`). Both back ends make it 0 or 1.
    pub(super) fn beside_truth(
        &mut self,
        node: &Node,
        own: Ty,
        other: Ty,
        env: &mut BTreeMap<String, Ty>,
    ) -> Ty {
        if own == Ty::I64 && other == Ty::Bool && self.truth(node, env) {
            Ty::Bool
        } else {
            own
        }
    }

    fn truth(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> bool {
        match node {
            Node::Paren(inner, _) => self.truth(inner, env),
            Node::Not { operand, .. } => self.truth(operand, env),
            Node::Logical { left, right, .. } => self.truth(left, env) && self.truth(right, env),
            Node::Binary { op, .. } => compares(&ast_bin(*op)),
            _ => self.node(node, env) == Ok(Ty::Bool),
        }
    }
}

pub(super) fn binary(op: &BinOp, left: Ty, right: Ty) -> Check<Ty> {
    // Two truth values are equal or not. Other bool operations have i1 width in MLIR, but word
    // width in the compiler.
    if left == Ty::Bool || right == Ty::Bool {
        return match (op, left == right) {
            (BinOp::Eq | BinOp::Ne, true) => Ok(Ty::Bool),
            _ => reject("lane.bool.width"),
        };
    }
    let (left, right) = match (value(left), value(right)) {
        (Ty::Never | Ty::Foreign, other) | (other, Ty::Never | Ty::Foreign) => (other, other),
        pair => pair,
    };
    equal(left, right)?;
    if left == Ty::U64 && compares(op) {
        return Ok(Ty::I64);
    }
    if !matches!(left, Ty::I64 | Ty::F64 | Ty::Never | Ty::Foreign) {
        return reject("lane.binop.non_scalar");
    }
    match op {
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => Ok(left),
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => Ok(Ty::I64),
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
            equal(left, Ty::I64)?;
            Ok(Ty::I64)
        }
    }
}
pub(super) fn ast_bin(op: ast::BinOp) -> BinOp {
    match op {
        ast::BinOp::Add => BinOp::Add,
        ast::BinOp::Sub => BinOp::Sub,
        ast::BinOp::Mul => BinOp::Mul,
        ast::BinOp::Div => BinOp::Div,
        ast::BinOp::Mod => BinOp::Mod,
        ast::BinOp::Eq => BinOp::Eq,
        ast::BinOp::Ne => BinOp::Ne,
        ast::BinOp::Lt => BinOp::Lt,
        ast::BinOp::Le => BinOp::Le,
        ast::BinOp::Gt => BinOp::Gt,
        ast::BinOp::Ge => BinOp::Ge,
    }
}
