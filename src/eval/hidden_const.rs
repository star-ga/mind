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
    let TypeAnn::Tuple { elements } = declared_result(value)? else {
        return None;
    };
    element_type_sentinel(elements.get(at)?)
}

/// The payload of `Some`, `Ok` or `Err` of the call `scrutinee`, where a name of `binds` hides a
/// constant.
pub(super) fn payload(scrutinee: &Node, path: &str, binds: &[Pattern]) -> Option<Vec<TypeAnn>> {
    let [Pattern::Ident(name)] = binds else {
        return None;
    };
    if !hides_const(name) {
        return None;
    }
    let TypeAnn::Generic { name: sum, args } = declared_result(scrutinee)? else {
        return None;
    };
    let at = match (sum.as_str(), path) {
        ("Option", "Option::Some") | ("Result", "Result::Ok") => 0,
        ("Result", "Result::Err") => 1,
        _ => return None,
    };
    Some(vec![args.get(at)?.clone()])
}
