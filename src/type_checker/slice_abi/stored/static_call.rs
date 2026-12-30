// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `S.k(x)` on the name of a type is the call of the function `s_k`, and each argument is judged as
//! in `s_k(x)`. It has no receiver, so no argument is the value of `S`.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::generic::function;
use super::types::{Ty, integer, is_float};
use super::{Stores, call_signature};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::doc::render_type;
use crate::type_checker::{TYPE_ERR_CODE, enum_variants_of};

/// The argument of such a call. Release 0.10.8 did not look at it and kept the low bits of an integer.
pub(super) const STATIC_ARGUMENT: &str = "the argument";
/// The same for the field of a variant, `E::A { v: x }`.
pub(super) const VARIANT_FIELD: &str = "the field";

impl Stores<'_> {
    /// The result of `receiver.method(args)` when `receiver` names a type; `None` for a value.
    pub(super) fn static_call(
        &mut self,
        (receiver, method): (&Node, &str),
        args: &[Node],
        span: Span,
    ) -> Option<Ty> {
        let Node::Lit(Literal::Ident(name), _) = receiver else {
            return None;
        };
        let is_type =
            self.fields.keys().any(|(owner, _)| owner == name) || enum_variants_of(name).is_some();
        if self.bound(name).is_some() || !is_type {
            return None;
        }
        let of = Ty::Is(TypeAnn::Named(name.clone()));
        let (params, ret) = call_signature(&function(&of, method)?, span)?;
        if params.len() != args.len() {
            return None;
        }
        for (param, arg) in params.iter().zip(args) {
            let found = self.store(arg, Some(Ty::Is(param.clone())), STATIC_ARGUMENT);
            // A `Vec` or a `Map` of std keeps a text as its address, as `vec_push(v, "a")` does.
            let keeps = matches!(name.as_str(), "Vec" | "Map");
            self.refuse_class(param, &found, arg, keeps);
        }
        Some(ret.map_or(Ty::Unknown, Ty::Is))
    }

    /// Refuse a float for an integer, an integer for a float and a text for one of the two.
    fn refuse_class(&mut self, param: &TypeAnn, found: &Ty, arg: &Node, keeps_text: bool) {
        let (Ty::Is(ty) | Ty::Free(ty)) = found else {
            return;
        };
        let text = matches!(ty, TypeAnn::Named(name) if name.eq_ignore_ascii_case("string"));
        let number = |ty: &TypeAnn| is_float(ty) || integer(ty).is_some();
        let other = is_float(param) && integer(ty).is_some()
            || integer(param).is_some() && is_float(ty)
            || number(param) && text && !keeps_text;
        if other {
            let (param, ty) = (render_type(param), render_type(ty));
            let way = match text {
                true => String::new(),
                false => format!("; write the cast `as {param}`"),
            };
            let message =
                format!("an argument of type `{param}` cannot hold a value of type `{ty}`{way}");
            self.report(message, arg.span(), TYPE_ERR_CODE);
        }
    }
}
