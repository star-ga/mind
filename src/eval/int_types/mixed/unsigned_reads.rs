// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a program reads a number above the largest `i64` as the `u64` that it is.
//!
//! `let t = 18446744073709551615;` writes no type, so the name is a `u64`. An order, a quotient, a
//! remainder, a shift to the right, a comparison with a signed value and a conversion to a float
//! give another value for a `u64` than for the `i64` with the same 64 bits. The native compiler
//! has the 64 bits and no type: the bridge refuses such a place.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::next_types::Types;
use super::{State, is_order, is_signed, noted};
use crate::ast::{BinOp, BitOp, Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::int_types::ty::{Int, is_float};
use crate::type_checker::nerve_walk::{any, walk};

/// Is `node` written `x as u64`? The native compiler reads two such values without a sign.
fn cast(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => cast(inner),
        Node::As { ty, .. } => matches!(ty, TypeAnn::Named(name) if name == "u64"),
        _ => false,
    }
}

/// Is `node` a literal above the largest `i64`? The parser keeps its 64 bits.
fn above(node: &Node) -> bool {
    matches!(node, Node::Lit(Literal::Int(n), _) if *n < 0)
}

/// Does the value of `node` depend on the sign of an operand that is a `u64`?
fn reads(node: &Node, types: &Types) -> bool {
    let unsigned = |node: &Node| types.of(node).int() == Some(Int::U64);
    match node {
        Node::Binary {
            op, left, right, ..
        } => {
            let sides = [&**left, &**right];
            let signed = |side: &&Node| is_signed(&types.of(side));
            sides.iter().any(|side| unsigned(side))
                && match op {
                    BinOp::Div | BinOp::Mod => true,
                    BinOp::Eq | BinOp::Ne => sides.iter().any(signed),
                    op => is_order(*op) && !sides.iter().any(|side| cast(side)),
                }
        }
        Node::Bitwise {
            op: BitOp::Shr,
            left,
            ..
        } => unsigned(left),
        Node::As { expr, ty, .. } => is_float(ty) && unsigned(expr),
        // A loop counts to a bare literal as the number too.
        Node::For { start, end, .. } => [start, end].iter().any(|of| above(of) || unsigned(of)),
        // A word below 0 in a pattern is `-1` or a number above the largest `i64`.
        Node::Match {
            scrutinee, arms, ..
        } => {
            let low = |of: &Pattern| matches!(of, Pattern::Literal(Literal::Int(n)) if *n < 0);
            unsigned(scrutinee) && arms.iter().any(|arm| low(&arm.pattern))
        }
        _ => false,
    }
}

/// The first such place of `module`. A program without a literal above the largest `i64` has none.
pub(crate) fn unsigned_read(module: &Module) -> Option<Span> {
    if !module.items.iter().any(|item| any(item, &above)) {
        return None;
    }
    let state = State {
        types: Types::asking(),
        ..State::default()
    };
    let types = noted(module, &|_| true, state).types;
    let mut found: Vec<Span> = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if reads(node, &types) {
                found.push(node.span());
            }
        });
    }
    found.into_iter().min_by_key(|at| at.start())
}
