// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declared width of a scalar constant.
//!
//! `const K: u8 = 200 + 100;` holds 44, as `let k: u8 = 200 + 100;` does. The
//! initializer is inlined or evaluated as an `i64` expression, so both engines
//! read it through the same `as` cast that a narrow type asks for.

use std::borrow::Cow;

use crate::ast::{Literal, Node, TypeAnn};

/// `value` as the constant declared with `ty` holds it. Only a narrow scalar and
/// an `f32` change it, and a literal that fits stays the literal it is. One without a
/// type that computes with a `u64` is an `i64` where that holds its number.
pub(crate) fn at_declared_width<'a>(value: &'a Node, ty: Option<&TypeAnn>) -> Cow<'a, Node> {
    let Some(ty) = ty else {
        #[cfg(feature = "std-surface")]
        if super::int_types::const_sign::is_small_of_u64(value) {
            return Cow::Owned(cast(value, TypeAnn::ScalarI64));
        }
        return Cow::Borrowed(value);
    };
    #[cfg(feature = "std-surface")]
    let ty = &super::type_aliases::resolve_active(ty);
    #[cfg(feature = "std-surface")]
    if super::float_ops::is_declared_f32(ty) && !is_f32(value) {
        return Cow::Owned(cast(value, TypeAnn::ScalarF32));
    }
    let Some(kind) = super::declared_width::narrow_scalar_kind(ty) else {
        return Cow::Borrowed(value);
    };
    let fits = |n: i64| super::declared_width::apply_narrow_kind(n, kind) == n;
    if matches!(value, Node::Lit(crate::ast::Literal::Int(n), _) if fits(*n)) {
        return Cow::Borrowed(value);
    }
    Cow::Owned(cast(value, ty.clone()))
}

/// The list `value` of a tensor with elements of the type `dtype`. A back end holds an element of 8 or 16
/// bits, and a `u32`, in 64 bits: each constant is written as the number that its type holds.
pub(crate) fn elements_at_width<'a>(value: &'a Node, dtype: &str) -> Cow<'a, Node> {
    let kind = super::declared_width::narrow_scalar_kind(&TypeAnn::Named(dtype.to_string()));
    let (Node::ArrayLit { elements, span }, Some(kind)) = (value, kind) else {
        return Cow::Borrowed(value);
    };
    let cut = |element: &Node| {
        let n = crate::opt::fold::const_int(element)?;
        let held = super::declared_width::apply_narrow_kind(n, kind);
        (held != n).then(|| Node::Lit(Literal::Int(held), element.span()))
    };
    if !elements.iter().any(|element| cut(element).is_some()) {
        return Cow::Borrowed(value);
    }
    let held = |element: &Node| cut(element).unwrap_or_else(|| element.clone());
    Cow::Owned(Node::ArrayLit {
        elements: elements.iter().map(held).collect(),
        span: *span,
    })
}

/// Is the constant expression `value` an `f32` by itself?
#[cfg(feature = "std-surface")]
fn is_f32(value: &Node) -> bool {
    match value {
        Node::As { ty, .. } => super::float_ops::is_declared_f32(ty),
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_f32(inner),
        Node::Binary { left, right, .. } => is_f32(left) || is_f32(right),
        Node::Lit(crate::ast::Literal::Ident(name), _) => crate::ir::module_const_type(name)
            .is_some_and(|ty| super::float_ops::is_declared_f32(&ty)),
        _ => false,
    }
}

fn cast(value: &Node, ty: TypeAnn) -> Node {
    Node::As {
        expr: Box::new(value.clone()),
        ty,
        span: value.span(),
    }
}
