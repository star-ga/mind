// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is the value of an expression a `u64`, in the tree evaluator?
//!
//! An evaluator integer is an untyped `i64`. `int_types` types each expression in its scope and
//! writes `as u64` where an operation needs the sign, so only a cast says so here: a name has no
//! mark of its own, and no declaration is read in the module of the caller.

use crate::ast::{BinOp, Node, TypeAnn};

pub(crate) fn is_u64(node: &Node) -> bool {
    match node {
        Node::As { ty, .. } => matches!(ty, TypeAnn::Named(name) if name == "u64"),
        Node::Paren(inner, _) => is_u64(inner),
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
            left,
            right,
            ..
        } => is_u64(left) || is_u64(right),
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, right, .. } => is_u64(left) || is_u64(right),
        _ => false,
    }
}
