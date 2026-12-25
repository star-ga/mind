// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `-x` of a float. The lowering writes `-x` as `0 - x` with an integer zero, which no float
//! operand takes: write the subtraction from `-0.0`, which changes the sign of each value.

use super::{Engine, Typer};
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
}
