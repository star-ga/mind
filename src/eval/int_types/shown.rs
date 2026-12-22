// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which integer types an engine reads from the shape of an operand.
//!
//! The lowering side mirrors `lower.rs::infer_narrow_arith_ty` (the width of an intermediate
//! result) and the value kinds of `src/mlir/lowering.rs` (a `u64` result keeps its mark). The
//! evaluator side mirrors `narrow_arith` and `unsigned`. A shape that is absent here gets its
//! type written, which costs an identity conversion and never changes a value.

use super::ty::{Int, Ty, width};
use super::{Engine, Typer};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::declared_width::NarrowScalar;

/// The width that an engine finds for an operand of an arithmetic expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lat {
    Narrow(NarrowScalar),
    Wide,
    /// The engine finds no type, and wraps by the other operand.
    Neutral,
}

impl Lat {
    pub(super) fn join(left: Lat, right: Lat) -> Lat {
        match (left, right) {
            (Lat::Wide, _) | (_, Lat::Wide) | (Lat::Neutral, Lat::Neutral) => Lat::Wide,
            (Lat::Narrow(a), Lat::Narrow(b)) if width(b) > width(a) => right,
            (Lat::Narrow(_), _) => left,
            (Lat::Neutral, _) => right,
        }
    }
}

fn of_type(ty: &TypeAnn, otherwise: Lat) -> Lat {
    match super::int_of(ty) {
        Some(Int::Narrow(kind)) => Lat::Narrow(kind),
        _ => otherwise,
    }
}

impl Typer<'_> {
    /// Write `node as ty`.
    pub(super) fn cast(&mut self, node: &mut Node, ty: &TypeAnn) {
        let span = node.span();
        let inner = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
        *node = Node::As {
            expr: Box::new(inner),
            ty: ty.clone(),
            span,
        };
        self.changed = true;
    }

    /// The width that the engine finds for `node`, after the pass typed its parts.
    pub(super) fn lattice(&self, node: &Node) -> Lat {
        match node {
            Node::Lit(Literal::Ident(name), _) => match self.bound(name) {
                Some(bound) if bound.seen && self.engine == Engine::Lowering => match &bound.ty {
                    Ty::Is(ty) => of_type(ty, Lat::Wide),
                    _ => Lat::Wide,
                },
                _ => Lat::Wide,
            },
            Node::Paren(inner, _) => self.lattice(inner),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => Lat::join(self.lattice(left), self.lattice(right)),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                ..
            } => self.lattice(left),
            Node::As { ty, .. } => of_type(&self.decls.resolve(ty), Lat::Wide),
            Node::Call { .. } | Node::FieldAccess { .. } | Node::IndexAccess { .. } => {
                match self.declared_leaf(node) {
                    Some(ty) => of_type(&ty, Lat::Neutral),
                    None => Lat::Neutral,
                }
            }
            _ => Lat::Neutral,
        }
    }

    /// Does an operation on `node` run unsigned as it is written?
    pub(super) fn reads_unsigned(&self, node: &Node) -> bool {
        let is_u64 = |ty: &TypeAnn| super::int_of(ty) == Some(Int::U64);
        match node {
            Node::Lit(Literal::Ident(name), _) => self
                .bound(name)
                .filter(|_| self.engine == Engine::Lowering)
                .is_some_and(|b| b.seen && b.ty.int() == Some(Int::U64)),
            Node::Paren(inner, _) => self.reads_unsigned(inner),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            }
            | Node::Bitwise { left, right, .. } => {
                self.reads_unsigned(left) || self.reads_unsigned(right)
            }
            Node::BitNot { operand, .. } => {
                self.engine == Engine::Lowering && self.reads_unsigned(operand)
            }
            Node::As { ty, .. } => is_u64(&self.decls.resolve(ty)),
            Node::Call { .. } | Node::IndexAccess { .. } => {
                self.declared_leaf(node).is_some_and(|ty| is_u64(&ty))
            }
            _ => false,
        }
    }

    /// Is `node` a 32-bit value of the back end, whose arithmetic wraps at 32 bits by itself?
    /// Only a parameter, a call and arithmetic on these are: any other 32-bit value lives in 64
    /// bits. The evaluator has 64-bit values only.
    pub(super) fn is_half(&self, node: &Node) -> bool {
        if self.engine == Engine::Evaluator {
            return false;
        }
        match node {
            Node::Lit(Literal::Int(_), _) => true,
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| b.half),
            Node::Paren(inner, _) => self.is_half(inner),
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.is_half(left) && self.is_half(right)
            }
            Node::Call { .. } => {
                let ty = self.declared_leaf(node);
                ty.is_some_and(|ty| matches!(super::int_of(&ty), Some(Int::Half(_))))
            }
            _ => false,
        }
    }

    /// The declared type of a call, a field or an element, when the lowering reads it. The
    /// evaluator reads the type of no such operand.
    fn declared_leaf(&self, node: &Node) -> Option<TypeAnn> {
        if self.engine == Engine::Evaluator {
            return None;
        }
        let found = match node {
            Node::Call { callee, span, .. } => {
                let found = self.decls.callee(callee, *span)?;
                found.ret.filter(|_| found.type_params.is_empty())
            }
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let owner = self.place(receiver)?;
                self.decls.field(owner.name()?, field)
            }
            Node::IndexAccess { receiver, .. } => match self.place(receiver)? {
                _ if matches!(**receiver, Node::Call { .. }) => None,
                Ty::Is(TypeAnn::Generic { name, args }) if name == "array" => args.first().cloned(),
                _ => None,
            },
            _ => None,
        };
        found.map(|ty| self.decls.resolve(&ty))
    }

    /// The type of a declared name, a field of one, or a call.
    fn place(&self, node: &Node) -> Option<Ty> {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                let bound = self.bound(name).filter(|b| b.seen)?;
                Some(bound.ty.clone())
            }
            Node::FieldAccess { .. } => self.declared_leaf(node).map(Ty::Is),
            Node::Call { .. } => self.declared_leaf(node).map(Ty::Is),
            _ => None,
        }
    }

    pub(super) fn show_unsigned(&mut self, node: &mut Node) {
        if !self.reads_unsigned(node) {
            self.cast(node, &TypeAnn::Named("u64".to_string()));
        }
    }
}
