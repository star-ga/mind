// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `-x` of a float. The lowering writes `-x` as `0 - x` with an integer zero, which no float
//! operand takes: write the subtraction from `-0.0`, which changes the sign of each value. And the
//! width of `-x` and `~x` of an integer.

use super::ty::{Int, Ty};
use super::{Engine, Origin, Typer};
use crate::ast::{BinOp, Literal, Node, TypeAnn};

impl Typer<'_> {
    pub(super) fn float_neg(&mut self, node: &mut Node, ty: &TypeAnn) {
        let single = match ty {
            TypeAnn::ScalarF32 => true,
            TypeAnn::ScalarF64 => false,
            TypeAnn::Named(name) if name == "f32" => true,
            TypeAnn::Named(name) if name == "f64" => false,
            _ => return,
        };
        let (Engine::Lowering, Node::Neg { operand, span }) = (self.engine, &mut *node) else {
            return;
        };
        // The lowering negates a written number itself.
        if matches!(**operand, Node::Lit(Literal::Float(_) | Literal::Int(_), _)) {
            return;
        }
        let span = *span;
        let right = std::mem::replace(&mut **operand, Node::Lit(Literal::Int(0), span));
        let mut left = Node::Lit(Literal::Float(-0.0), span);
        if single {
            self.cast(&mut left, ty);
        }
        *node = Node::Binary {
            op: BinOp::Sub,
            left: Box::new(left),
            right: Box::new(right),
            span,
        };
        self.changed = true;
    }

    pub(super) fn unary(&mut self, node: &mut Node) -> Ty {
        let minus = matches!(node, Node::Neg { .. }).then(|| node.span());
        let (Node::Neg { operand, .. } | Node::BitNot { operand, .. }) = &mut *node else {
            return Ty::No;
        };
        let made = self.made(operand);
        if minus.is_some() {
            self.held_float(operand);
        }
        let later = self.counted(operand) == Some(Origin::Payload);
        let ty = self.expr(operand);
        self.unheld_minus(minus, operand, &ty, made);
        self.payload_negated(operand, &ty);
        // `-v` and `~v` of a later payload that is a `u64` are an `i64` until 0.11 refuses them.
        if later && ty.int() == Some(Int::U64) {
            // The check asks for the minus as it is written.
            if !self.mixed.unheld.asked() {
                self.cast(operand, &TypeAnn::ScalarI64);
            }
            return Ty::Is(TypeAnn::ScalarI64);
        }
        // `~a` of a `u8` has 8 bits, and `-a` of an `i8` wraps at 8 bits.
        let wraps = match ty.int() {
            Some(Int::Narrow(_)) => true,
            Some(Int::Half(_)) => !self.is_half(operand),
            _ => false,
        };
        if let (true, Ty::Is(ann)) = (wraps, &ty) {
            self.cast(node, ann);
        }
        if let Ty::Is(ann) = &ty {
            self.float_neg(node, ann);
        }
        ty
    }
}
