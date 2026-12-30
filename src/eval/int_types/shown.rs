// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which integer types an engine reads from the shape of an operand.
//!
//! The lowering side mirrors `lower.rs::infer_narrow_arith_ty` (the width of an intermediate
//! result) and the value kinds of `src/mlir/lowering.rs` (a `u64` result keeps its mark). The
//! evaluator side mirrors `narrow_arith` and `unsigned`. A shape that is absent here gets its
//! type written, which costs an identity conversion and never changes a value.

use super::mixed::first_sign::Ask;
use super::ty::{Int, Ty, width};
use super::{Engine, Typer};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::closures::node_children_ref;
use crate::eval::declared_width::NarrowScalar;
use crate::eval::operand_order::assigned::{Of, in_node};
use crate::opt::comptime::eval_const_i64;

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

/// Does a loop in `node` assign the `name` of the code around it?
fn loop_assigns(node: &Node, name: &str) -> bool {
    if matches!(
        node,
        Node::For { .. } | Node::ForEach { .. } | Node::While { .. }
    ) {
        return in_node(node, Of::Variable).iter().any(|one| one == name);
    }
    node_children_ref(node)
        .into_iter()
        .any(|child| loop_assigns(child, name))
}

impl Typer<'_> {
    /// Write `node as ty`.
    pub(super) fn cast(&mut self, node: &mut Node, ty: &TypeAnn) {
        if self.engine == Engine::Updates {
            return;
        }
        let span = node.span();
        let inner = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
        *node = Node::As {
            expr: Box::new(inner),
            ty: ty.clone(),
            span,
        };
        self.changed = true;
    }

    /// The counter of a loop has 64 bits: widen a start that the back end holds in 32.
    pub(super) fn count_wide(&mut self, start: &mut Node) {
        if self.is_half(start) && eval_const_i64(start).is_none() {
            self.cast(start, &TypeAnn::ScalarI64);
        }
    }

    /// A loop carries its variables in 64 bits: widen the 32-bit start of one that a loop in
    /// `rest` assigns.
    pub(super) fn carry_wide(&mut self, node: &mut Node, rest: &[Node]) {
        let (name, ann, value) = match node {
            Node::Let {
                name, ann, value, ..
            } => (name, Some(ann), value),
            Node::Assign { name, value, .. } => (name, None, value),
            _ => return,
        };
        let of_half = self
            .bound(name)
            .is_some_and(|b| matches!(b.ty.int(), Some(Int::Half(_))));
        let half = self.is_half(value) || (of_half && self.may_be_half(value));
        let half = half && self.engine != Engine::Updates && eval_const_i64(value).is_none();
        if !half || !rest.iter().any(|stmt| loop_assigns(stmt, name)) {
            return;
        }
        if let Some(ann) = ann.filter(|ann| ann.is_none()) {
            *ann = self.bound(name).map(|bound| bound.ty.clone().ann());
        }
        self.cast(value, &TypeAnn::ScalarI64);
        self.mark(name, |bound| {
            (bound.half, bound.may_be_half) = (false, false)
        });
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
            // A C call hands its result to 64-bit operations: only a written cast wraps them.
            Node::Call { span, .. } | Node::MethodCall { span, .. }
                if self.halves.contains(span) =>
            {
                true
            }
            Node::Call { callee, span, .. } => {
                let found = self.decls.callee(callee, *span);
                let own = found.is_some_and(|found| !found.foreign);
                let ty = self.declared_leaf(node).filter(|_| own);
                ty.is_some_and(|ty| matches!(super::int_of(&ty), Some(Int::Half(_))))
            }
            Node::MethodCall { span, .. } => self.mixed.half_methods.contains(span),
            _ => false,
        }
    }

    /// Can `node`, of a type of 32 bits, be such a value? No is the answer only where the back end
    /// surely has it in 64 bits: a literal, a part of a record or a list, a cast.
    pub(super) fn may_be_half(&self, node: &Node) -> bool {
        match node {
            _ if self.engine != Engine::Lowering => false,
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_some_and(|b| b.half || b.may_be_half)
            }
            Node::Lit(..) => false,
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. } => self.may_be_half(inner),
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.may_be_half(left) || self.may_be_half(right)
            }
            // The names inside of a block are not known behind it.
            Node::If { .. }
            | Node::Match { .. }
            | Node::Block { .. }
            | Node::Region { .. }
            | Node::MethodCall { .. } => true,
            _ => self.is_half(node),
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

    /// A `print` reads the sign of a number from its text: a `u64` gets the cast in any form. The
    /// build writes the number of an enum value, as a cast gives it, and not the tag.
    pub(super) fn print(&mut self, args: &mut [Node]) -> Ty {
        for arg in args {
            self.ask_sign(arg, Some(Ask::Shown));
            self.lend(arg);
            self.whole_place(arg);
            let ty = self.expr(arg);
            let above = self.is_whole(arg);
            if (above || ty.int() == Some(Int::U64)) && !crate::eval::unsigned::is_u64(arg) {
                self.cast(arg, &TypeAnn::Named("u64".to_string()));
            }
            let all = self.numbers(&ty);
            if self.engine == Engine::Lowering && !all.is_empty() {
                self.read_number(arg, all);
                self.cast(arg, &TypeAnn::ScalarI64);
            }
        }
        Ty::No
    }

    pub(super) fn show_unsigned(&mut self, node: &mut Node) {
        if !self.reads_unsigned(node) {
            self.cast(node, &TypeAnn::Named("u64".to_string()));
        }
    }
}
