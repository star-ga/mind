// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001: a function that ends with a push or an insert gives the collection that took the entry.
//! It has to be of the type of the result: read as another one it gives lengths and entries that
//! are parts of addresses.

use super::addresses::is_number;
use super::{RESULT, Stores, Want};
use crate::ast::{Node, TypeAnn};
use crate::doc::render_type;
use crate::eval::int_types::generics::HOLE;
use crate::type_checker::TYPE_ERR_CODE;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;

/// The kind and the parts of a collection type, also behind a borrow. `Vec<T>` and `array<T>` are
/// one list, and `bytes` is a list of `u8`.
fn shape(ty: &TypeAnn) -> Option<(&'static str, Vec<TypeAnn>)> {
    match ty {
        TypeAnn::Ref { target, .. } => shape(target),
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => {
            Some(("list", vec![(**element).clone()]))
        }
        TypeAnn::Named(name) if name == "bytes" => {
            Some(("list", vec![TypeAnn::Named("u8".to_string())]))
        }
        TypeAnn::Generic { name, args } => match name.as_str() {
            "array" | "Vec" => Some(("list", args.clone())),
            "map" => Some(("map", args.clone())),
            "set" => Some(("set", args.clone())),
            _ => None,
        },
        _ => None,
    }
}

/// Can a value of the type `found` be one of the type `want`? A part that no declaration decides,
/// and a type parameter of the function, admit.
fn admits(want: &TypeAnn, found: &TypeAnn, open: &[String]) -> bool {
    let free =
        |ty: &TypeAnn| matches!(ty, TypeAnn::Named(name) if name == HOLE || open.contains(name));
    if free(want) || free(found) {
        return true;
    }
    if let (Some((a, left)), Some((b, right))) = (shape(want), shape(found)) {
        let mut parts = left.iter().zip(&right);
        return a == b && parts.all(|(x, y)| admits(x, y, open));
    }
    crate::type_checker::slice_abi::provenance::same_type(want, found)
}

impl Stores<'_> {
    /// Refuse `node`, the line that ends a way of a function, when it is a mutator of a
    /// collection that is not of the type of `want`. A receiver without a known type, and one
    /// that is no collection, is admitted: its method is the program's own. Gives the place that
    /// is still to judge: a mutator is no value of a result that is a number, and the warning
    /// `no_value` names that way where the result is read.
    pub(super) fn check_end<'w>(
        &mut self,
        node: &Node,
        want: Option<Want<'w>>,
    ) -> Option<Want<'w>> {
        let place = want?;
        let number = place.place == RESULT && is_number(place.ty);
        let Node::MethodCall {
            receiver, method, ..
        } = node
        else {
            return want;
        };
        let judged = number || shape(place.ty).is_some();
        if !judged || !COLLECTION_MUTATORS.contains(&method.as_str()) {
            return want;
        }
        let of = self.quiet(receiver).ann();
        if shape(&of).is_none() || !number && admits(place.ty, &of, &self.open) {
            return want;
        }
        if number {
            return None;
        }
        let message = format!(
            "{} of type `{}` cannot hold this `{}`: the line gives the collection that takes the \
             entry; write the result on a line of its own after it",
            place.place,
            render_type(place.ty),
            render_type(&of)
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        want
    }
}
