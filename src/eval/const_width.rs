// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declared width of a scalar constant.
//!
//! `const K: u8 = 200 + 100;` holds 44, as `let k: u8 = 200 + 100;` does. The
//! initializer is inlined or evaluated as an `i64` expression, so both engines
//! read it through the same `as` cast that a narrow type asks for.

use std::borrow::Cow;

use crate::ast::{Node, TypeAnn};

/// `value` as the constant declared with `ty` holds it. Only a narrow scalar
/// changes it, and a literal that fits stays the literal it is. One without a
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
    let Some(kind) = super::declared_width::narrow_scalar_kind(ty) else {
        return Cow::Borrowed(value);
    };
    let fits = |n: i64| super::declared_width::apply_narrow_kind(n, kind) == n;
    if matches!(value, Node::Lit(crate::ast::Literal::Int(n), _) if fits(*n)) {
        return Cow::Borrowed(value);
    }
    Cow::Owned(cast(value, ty.clone()))
}

fn cast(value: &Node, ty: TypeAnn) -> Node {
    Node::As {
        expr: Box::new(value.clone()),
        ty,
        span: value.span(),
    }
}
