// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which form an array literal takes, for the names and the reads that follow it: a literal with
//! an element that is no constant is a `std.vec` record, and a literal of constants (or one of a
//! declared `[T; N]`) is a value of the length that is written.

use super::{
    ARRAY_VEC_SENTINEL, FIXED_BYTES_SENTINEL, HashMap, LoweringContext, MAP_SENTINEL,
    MAP_STR_SENTINEL, MUT_SLICE_VEC_SENTINEL, SET_SENTINEL, SET_STR_SENTINEL, SLICE_VEC_SENTINEL,
    ScopeMap, byte_index, collection_mark, collection_sentinel_for_ty, element_type_sentinel,
    extract_const_i64, fixed_array, is_array_surface_type, is_growable_bytes_init,
    lower_array_surface_lit, lower_expr,
};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::closures::node_children_ref;
use crate::eval::struct_resolver::release_0108;
use crate::ir::{IRModule, ValueId};

/// The key beside a name that holds a fixed array: its length. The owner of the name stays as it
/// is, so no method call takes the length for a type.
pub(super) fn length_key(name: &str) -> String {
    format!("__fixed__{name}")
}

/// The owner of the name of `let x = [..]` whose literal builds a record, and of its elements.
pub(super) fn literal_owner(
    ann: &Option<TypeAnn>,
    value: &Node,
) -> Option<(String, Option<String>)> {
    let Node::ArrayLit { elements, .. } = value else {
        return None;
    };
    if ann.is_some() || elements.iter().all(|e| extract_const_i64(e).is_some()) {
        return None;
    }
    let rows = elements.iter().all(|e| matches!(e, Node::ArrayLit { .. }));
    let row = rows.then(|| ARRAY_VEC_SENTINEL.to_string());
    Some((ARRAY_VEC_SENTINEL.to_string(), row))
}

/// The written length of the fixed array that `let x = value` binds: a literal of a declared
/// `[T; N]`, a literal of constants, or the name of one of them.
pub(super) fn bound_length(
    ann: &Option<TypeAnn>,
    value: &Node,
    struct_env: &ScopeMap<String>,
) -> Option<String> {
    match value {
        Node::ArrayLit { elements, .. } => match ann {
            Some(TypeAnn::Array { length, .. }) => Some(length.to_string()),
            None if !elements.is_empty()
                && elements.iter().all(|e| extract_const_i64(e).is_some()) =>
            {
                Some(elements.len().to_string())
            }
            _ => None,
        },
        Node::Lit(Literal::Ident(source), _) => struct_env.get(&length_key(source)).cloned(),
        _ => None,
    }
}

/// The owner of a name with an element type that holds a new literal of constants. No type has
/// this name.
const LITERAL: &str = "a literal of constants";

/// What the names know after `stmt`. `name = value` gives its name the length of the new value,
/// or none: a name that holds a new literal of constants keeps no record beside it. An assignment
/// inside of a statement (a branch, a loop) may run or not, so it ends the length of its name
/// unless it writes a literal of that length. A name with no length is read as a record, which the
/// back end refuses for a literal of constants: it is never read with the older length.
pub(super) fn after(stmt: &Node, struct_env: &mut ScopeMap<String>) {
    let Node::Assign { name, value, .. } = stmt else {
        return inside(stmt, struct_env);
    };
    inside(value, struct_env);
    let key = length_key(name);
    match bound_length(&None, value, struct_env) {
        Some(length) => {
            // A written element type stays for a read and for a second name of the value.
            if struct_env.contains_key(&format!("__elem__{name}")) {
                struct_env.insert(name.clone(), LITERAL.to_string());
            } else {
                struct_env.remove(name);
            }
            struct_env.insert(key, length);
        }
        None => {
            struct_env.remove(&key);
        }
    }
}

/// [`after`] for the assignments that `node` holds.
fn inside(node: &Node, struct_env: &mut ScopeMap<String>) {
    if let Node::Assign { name, value, .. } = node {
        let key = length_key(name);
        // A name in `value` may be another one inside of the statement: only a literal tells.
        let literal = matches!(**value, Node::ArrayLit { .. });
        if !literal || bound_length(&None, value, struct_env).as_ref() != struct_env.get(&key) {
            struct_env.remove(&key);
        }
    }
    for child in node_children_ref(node) {
        inside(child, struct_env);
    }
}

/// The length of `collection` when it is the name of a fixed array.
pub(super) fn fixed_length(collection: &Node, struct_env: &ScopeMap<String>) -> Option<i64> {
    let Node::Lit(Literal::Ident(name), _) = collection else {
        return None;
    };
    struct_env.get(&length_key(name))?.parse().ok()
}

/// `receiver[i]` is itself a `std.vec` record: a row of a named array of arrays.
pub(super) fn is_row(receiver: &Node, struct_env: &ScopeMap<String>) -> bool {
    let Node::Lit(Literal::Ident(name), _) = receiver else {
        return false;
    };
    struct_env
        .get(name)
        .is_some_and(|o| o == ARRAY_VEC_SENTINEL)
        && struct_env
            .get(&format!("__elem__{name}"))
            .is_some_and(|e| e == ARRAY_VEC_SENTINEL)
}

/// One element of a `std.vec` literal: an array inside of it is a record too.
pub(super) fn element(
    value: &Node,
    ir: &mut IRModule,
    env: &ScopeMap<ValueId>,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
    context: &mut LoweringContext,
) -> ValueId {
    match value {
        Node::Paren(inner, _) => element(inner, ir, env, struct_env, receiver_types, context),
        Node::ArrayLit { elements, .. } => {
            lower_array_surface_lit(elements, ir, env, struct_env, receiver_types, context)
        }
        _ => lower_expr(value, ir, env, struct_env, receiver_types, context),
    }
}

/// The value of `let x: T = value` in every kind of block: a fixed array `[T; N]` and a list
/// `array<T>` (or `bytes`) from a literal take the form of their type, and each other value is an
/// expression. One place for all blocks, so a list in a loop is the list of a function body.
pub(super) fn let_value(
    ann: &Option<TypeAnn>,
    value: &Node,
    ir: &mut IRModule,
    env: &ScopeMap<ValueId>,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
    context: &mut LoweringContext,
) -> ValueId {
    let other = |node: &Node, ir: &mut IRModule, context: &mut LoweringContext| {
        lower_expr(node, ir, env, struct_env, receiver_types, context)
    };
    match (ann, value) {
        (Some(TypeAnn::Array { element, length }), _) => {
            fixed_array::lower_binding(element, *length, value, ir, other, context)
        }
        (_, Node::ArrayLit { elements, .. })
            if is_array_surface_type(ann) || is_growable_bytes_init(ann, value) =>
        {
            lower_array_surface_lit(elements, ir, env, struct_env, receiver_types, context)
        }
        _ => other(value, ir, context),
    }
}

/// Element tracking value for an `array<T>` annotation (the `T` sentinel), or
/// None. Stored under the `__elem__<name>` struct_env key so a for-each over an
/// IDENT array recovers the element type the array sentinel drops.
pub(super) fn array_element_track(ty: &TypeAnn) -> Option<String> {
    match ty {
        TypeAnn::Generic { name, args } if name == "array" => element_type_sentinel(args.first()?),
        TypeAnn::Slice { element, .. } => element_type_sentinel(element),
        TypeAnn::Ref { target, .. } if !release_0108::is_on() => array_element_track(target),
        _ => None,
    }
}

/// Resolve the collection sentinel of a method-call / index RECEIVER, covering
/// an Ident bound to a collection (via `struct_env`), a struct-FIELD access
/// whose declared field type is a collection, and a typed function CALL
/// (`analyzed.determinism.contains_key(...)`). For the field case the base
/// struct type comes from the `receiver_types` side-table (the same source the
/// FieldAccess read path uses), then the field's declared type is looked up in
/// `struct_field_types`; calls use the pre-registered ABI signature. None for a
/// non-collection receiver (the caller falls through to normal struct / UFCS).
pub(super) fn receiver_collection_sentinel(
    receiver: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<&'static str> {
    let receiver = release_0108::seen(receiver)?;
    match receiver {
        Node::Lit(Literal::Ident(v), _) => {
            match struct_env.get(v).map(|s| collection_mark(s, ir)) {
                Some(ARRAY_VEC_SENTINEL) => Some(ARRAY_VEC_SENTINEL),
                Some(SLICE_VEC_SENTINEL) => Some(SLICE_VEC_SENTINEL),
                Some(MUT_SLICE_VEC_SENTINEL) => Some(MUT_SLICE_VEC_SENTINEL),
                Some(MAP_SENTINEL) => Some(MAP_SENTINEL),
                Some(MAP_STR_SENTINEL) => Some(MAP_STR_SENTINEL),
                Some(SET_SENTINEL) => Some(SET_SENTINEL),
                Some(SET_STR_SENTINEL) => Some(SET_STR_SENTINEL),
                Some(track) if byte_index::is_param_sentinel(track) => Some(FIXED_BYTES_SENTINEL),
                // A local of another type hides the `const` of its name.
                _ if struct_env.contains_key(v) => None,
                // Not a local/param — may be a module-level `const` of collection
                // type (`BACKEND_AVAILABILITY.get(p)` where `const … : map<…>`).
                _ => crate::ir::module_const_type(v).and_then(|t| collection_sentinel_for_ty(&t)),
            }
        }
        Node::IndexAccess { receiver: base, .. } if is_row(base, struct_env) => {
            Some(ARRAY_VEC_SENTINEL)
        }
        // The integer pass writes the type of a collection that a method of a map gives.
        Node::As { ty, .. } if matches!(ty, crate::ast::TypeAnn::Generic { .. }) => {
            collection_sentinel_for_ty(ty)
        }
        // A struct field, a call, or `coll[i]` of a struct array FIELD
        // (`next.scopes[i]` where `scopes: array<map<K,V>>` → the map sentinel).
        _ => byte_index::with_receiver_type(
            receiver,
            ir,
            struct_env,
            receiver_types,
            collection_sentinel_for_ty,
        ),
    }
}
