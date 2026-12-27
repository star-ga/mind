// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name that a `match` pattern or a tuple `let` binds hides the `const` map or set of that name.
//! A method on a name with no type of its own reads the constant, so such a binding takes the type
//! that the called function declares for it. Where no type is declared, nothing changes: the value
//! may well be a map or a set of the same type, which that read handles.

use super::{collection_sentinel_for_ty, element_type_sentinel, generic_instance};
use crate::ast::{Node, Pattern, TypeAnn};

/// Is `name` the name of a `const` map or set?
pub(super) fn hides_const(name: &str) -> bool {
    crate::ir::module_const_type(name)
        .and_then(|ty| collection_sentinel_for_ty(&ty))
        .is_some()
}

/// The type that the function called in `value` declares for its result.
fn declared_result(value: &Node) -> Option<TypeAnn> {
    match value {
        Node::Paren(inner, _) => declared_result(inner),
        Node::Call { callee, args, span } => generic_instance::call_result(callee, args, *span),
        _ => None,
    }
}

/// The owner of element `at` of the tuple that `value` gives, for a `name` that hides a constant.
pub(super) fn element_owner(name: &str, value: &Node, at: usize) -> Option<String> {
    if !hides_const(name) {
        return None;
    }
    let TypeAnn::Tuple { elements } = declared(value)? else {
        return None;
    };
    element_type_sentinel(elements.get(at)?)
}

/// The type of the part `part` of the tuple that is the payload `at`, when `name` hides a constant
/// and the part is a collection. Any other part has no annotation, so its lowering is unchanged.
pub(super) fn part_ann(
    payload: Option<&Vec<TypeAnn>>,
    (at, part): (usize, usize),
    name: &str,
) -> Option<TypeAnn> {
    let TypeAnn::Tuple { elements } = payload?.get(at).filter(|_| hides_const(name))? else {
        return None;
    };
    let ty = elements.get(part)?;
    element_type_sentinel(ty).map(|_| ty.clone())
}

/// The payload of `Some`, `Ok` or `Err`, where a name inside `binds` hides a constant.
/// The scrutinee may be the call or a name whose `let` wrote the sum type.
pub(super) fn payload(scrutinee: &Node, path: &str, binds: &[Pattern]) -> Option<Vec<TypeAnn>> {
    if !binds.iter().any(hides_in) {
        return None;
    }
    let TypeAnn::Generic { name: sum, args } = declared(scrutinee)? else {
        return None;
    };
    let at = match (sum.as_str(), path) {
        ("Option", "Option::Some") | ("Result", "Result::Ok") => 0,
        ("Result", "Result::Err") => 1,
        _ => return None,
    };
    Some(vec![args.get(at)?.clone()])
}

fn hides_in(pat: &Pattern) -> bool {
    match pat {
        Pattern::Ident(name) => hides_const(name),
        Pattern::Tuple(inner) => inner.iter().any(hides_in),
        Pattern::EnumVariant { args, .. } => args.iter().any(hides_in),
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, pat)| hides_in(pat)),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// The type that is written for `value`: the result of a called function, or the one of a name.
fn declared(value: &Node) -> Option<TypeAnn> {
    if let Some(ty) = declared_result(value) {
        return Some(ty);
    }
    match value {
        Node::Paren(inner, _) => declared(inner),
        Node::Lit(crate::ast::Literal::Ident(name), _) => {
            super::NARROW_LOCALS.with(|n| n.borrow().get(name).cloned())
        }
        _ => None,
    }
}
