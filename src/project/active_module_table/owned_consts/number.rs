// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The whole number that a constant expression holds, however it is written.
//!
//! Only arithmetic whose result does not depend on the width of its type is worked out.

use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::eval::declared_width::{apply_narrow_kind, narrow_scalar_kind};

/// A number and its type: `None` for the `i64` of a text with no written type.
pub(crate) type Number = (i64, Option<TypeAnn>);

/// `number` as a value of the whole type `ty` holds it. `None` for another type.
pub(crate) fn typed(number: i64, ty: &TypeAnn) -> Option<Number> {
    if let Some(kind) = narrow_scalar_kind(ty) {
        return Some((apply_narrow_kind(number, kind), Some(ty.clone())));
    }
    let whole = match ty {
        TypeAnn::ScalarI64 => true,
        TypeAnn::Named(name) => name == "i64" || name == "u64",
        _ => false,
    };
    whole.then(|| (number, Some(ty.clone())))
}

/// Is arithmetic on a value of `ty` that of an `i64`?
fn wide(ty: &Option<TypeAnn>) -> bool {
    matches!(ty, None | Some(TypeAnn::ScalarI64))
}

/// `node` as sums, differences and products of numbers and of the names that `named` gives.
/// `None` where it cannot be told: another form, an unknown name, arithmetic in another type
/// than `i64`, an overflow.
pub(crate) fn of(
    node: &Node,
    named: &mut dyn FnMut(&str, Span) -> Option<Number>,
) -> Option<Number> {
    match node {
        Node::Lit(Literal::Int(number), _) => Some((*number, None)),
        Node::Lit(Literal::Ident(name), span) => named(name, *span),
        Node::Paren(inner, _) => of(inner, named),
        Node::Neg { operand, .. } => {
            let (number, ty) = of(operand, named)?;
            let negated = number.checked_neg()?;
            wide(&ty).then_some((negated, ty))
        }
        Node::Binary {
            op, left, right, ..
        } => {
            let (a, first) = of(left, named)?;
            let (b, second) = of(right, named)?;
            let number = match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                _ => None,
            }?;
            (wide(&first) && wide(&second)).then_some((number, first.or(second)))
        }
        Node::As { expr, ty, .. } => typed(of(expr, named)?.0, ty),
        _ => None,
    }
}
