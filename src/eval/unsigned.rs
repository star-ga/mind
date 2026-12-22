// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is the value of an expression a `u64`, in the tree evaluator?
//!
//! An evaluator integer is an untyped `i64`, so its signedness comes from the declarations:
//! a binding, a parameter, a declared return, a cast, and arithmetic with a `u64` operand
//! (`src/mlir/lowering.rs` selects `ult` / `divui` / `shrui` when either operand is one).
//! Not covered, so signed here and unsigned in the build: an element of an `array<u64>`, the
//! payload of an `Option<u64>`, and an unannotated `let` of an `if` value.

use std::borrow::Cow;

use super::declared_width::{self, NarrowScalar};
use crate::ast::{BinOp, Literal, Node, TypeAnn};

/// The full unsigned width: a signedness mark in the narrow-locals registry, never a mask.
pub(crate) const U64: NarrowScalar = NarrowScalar::Unsigned(64);

/// [`U64`] when `ty` is `u64`, through a module-local alias.
pub(crate) fn kind(ty: &TypeAnn) -> Option<NarrowScalar> {
    #[cfg(feature = "std-surface")]
    let ty = &super::type_aliases::resolve_active(ty);
    matches!(ty, TypeAnn::Named(name) if name == "u64").then_some(U64)
}

/// The type of `let name: ann = value`: an unannotated `u64` value makes a `u64` binding.
pub(crate) fn let_type<'a>(ann: &'a Option<TypeAnn>, value: &Node) -> Cow<'a, Option<TypeAnn>> {
    if ann.is_none() && is_u64(value) {
        return Cow::Owned(Some(TypeAnn::Named("u64".to_string())));
    }
    Cow::Borrowed(ann)
}

/// The type under which the evaluator records a parameter: a type parameter of a generic
/// function has the type that the argument is written with (`id(x as u64)`).
pub(crate) fn param_type<'a>(generics: &[String], ty: &'a TypeAnn, arg: &'a Node) -> &'a TypeAnn {
    match (ty, arg) {
        (TypeAnn::Named(name), Node::As { ty: given, .. }) if generics.contains(name) => given,
        _ => ty,
    }
}

pub(crate) fn is_u64(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Ident(name), _) => {
            declared_width::NARROW_LOCALS.with(|m| m.borrow().get(name) == Some(&U64))
        }
        Node::As { ty, .. } => kind(ty).is_some(),
        Node::Paren(inner, _) => is_u64(inner),
        Node::Call { callee, span, .. } => {
            let found = super::resolve_user_fn(callee, *span).ok().flatten();
            found.is_some_and(|f| f.ret_type.as_ref().and_then(kind).is_some())
        }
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
