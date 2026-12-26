// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operator on two arrays `[T; N]` gives for each element what it gives for two values of `T`.
//!
//! The back end holds each whole number of an array in 64 bits and applies one operation to the
//! whole array: it knows no sign, no width and no count of a shift, and it does not stop at a
//! division by 0. Where one of these matters the operator is written as a loop over the elements:
//! `{ let l = a; let r = b; let mut o = l; for i in 0..N { o[i] = l[i] / r[i]; } o }`.

use super::ty::{Ty, int_of};
use super::{Engine, Typer};
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};

/// Does the back end give the wrong number for `node` on two arrays with elements of `bits` bits?
fn by_element(node: &Node, bits: u32) -> bool {
    match node {
        Node::Binary { op, .. } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul => bits < 64,
            BinOp::Div | BinOp::Mod => true,
            _ => false,
        },
        Node::Bitwise { op, .. } => matches!(op, BitOp::Shl | BitOp::Shr),
        _ => false,
    }
}

/// The two operands of `node`.
fn sides(node: &mut Node) -> Option<[&mut Node; 2]> {
    match node {
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            Some([&mut **left, &mut **right])
        }
        _ => None,
    }
}

impl Typer<'_> {
    pub(super) fn operator(&mut self, node: &mut Node) -> Ty {
        let ty = match node {
            Node::Binary { .. } => self.binary(node),
            _ => self.bitwise(node),
        };
        let Ty::Is(TypeAnn::Array { element, length }) = &ty else {
            return ty;
        };
        let int = int_of(&self.decls.resolve(element));
        let asks = int.is_some_and(|int| by_element(node, int.bits()));
        if self.engine != Engine::Lowering || !asks {
            return ty;
        }
        let same = sides(node).is_some_and(|sides| {
            // The sides are typed already: a copy gives the type once more.
            sides.into_iter().all(|side| {
                let literal = matches!(side, Node::ArrayLit { elements, .. }
                    if elements.len() == *length as usize);
                literal || self.expr(&mut side.clone()) == ty
            })
        });
        if !same {
            return ty;
        }
        self.mixed.names += 1;
        let number = self.mixed.names;
        *node = loop_over(node, &ty, i64::from(*length), number);
        self.changed = true;
        self.expr(node)
    }
}

/// `node`, whose sides have the type `ty` with `length` elements, as a loop.
fn loop_over(node: &mut Node, ty: &Ty, length: i64, number: usize) -> Node {
    let span = node.span();
    let [left, right, out, at] =
        ["left", "right", "out", "at"].map(|part| format!("__mind_array_{number}_{part}"));
    let read = |name: &str| Node::Lit(Literal::Ident(name.to_string()), span);
    let element = |name: &str| Node::IndexAccess {
        receiver: Box::new(read(name)),
        index: Box::new(read(&at)),
        span,
    };
    let bind = |name: &str, mutable: bool, value: Node| Node::Let {
        name: name.to_string(),
        mutable,
        ann: Some(ty.clone().ann()),
        value: Box::new(value),
        span,
    };
    let mut each = std::mem::replace(node, zero(span));
    let mut whole = Vec::new();
    if let Some(sides) = sides(&mut each) {
        for (side, name) in sides.into_iter().zip([&left, &right]) {
            let value = std::mem::replace(side, element(name));
            whole.push(bind(name, false, value));
        }
    }
    whole.push(bind(&out, true, read(&left)));
    whole.push(Node::For {
        var: at.clone(),
        start: Box::new(zero(span)),
        end: Box::new(Node::Lit(Literal::Int(length), span)),
        body: vec![Node::IndexAssign {
            receiver: Box::new(read(&out)),
            index: Box::new(read(&at)),
            value: Box::new(each),
            span,
        }],
        attrs: Vec::new(),
        span,
    });
    whole.push(read(&out));
    Node::Block { stmts: whole, span }
}

fn zero(span: Span) -> Node {
    Node::Lit(Literal::Int(0), span)
}
