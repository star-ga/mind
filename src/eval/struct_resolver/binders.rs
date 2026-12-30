// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a `for`, a `for .. in`, a tuple `let` and a pattern know about the names
//! they bind.
//!
//! A new name takes the type of what it is bound to, never the type of an older
//! name with the same spelling. A type is described as a struct name, `[` and the
//! element of a collection, `{` and the value of a map, or `(` and the slots of
//! a tuple with `,` between them. The description of a binding stands under a key
//! of its own, which only these binders read.

use crate::ast::{Literal, Node, TypeAnn};
use crate::scope_map::ScopeMap;

use super::inference::{
    NON_AGGREGATE_BINDING, call_type, copied, fixed_array_element_key, infer_array_element_struct,
    infer_struct, method_type,
};
use super::{Callees, FieldTypes, pattern_names, release_0108};

fn desc_key(name: &str) -> String {
    format!("\0type:{name}")
}

/// The key of the description of a struct field, beside the struct-typed fields.
pub(super) fn field_desc_key(field: &str) -> String {
    format!("\0type:{field}")
}

/// The owner under which the description of a type alias stands.
pub(super) const ALIAS: &str = "\0alias";

/// Whether a field or alias description is worth keeping: it ends at a struct,
/// or it is a tuple.
pub(super) fn leads_to_struct(desc: &str, struct_defs: &[String]) -> bool {
    let inner = desc.trim_start_matches(['[', '{']);
    inner.starts_with('(') || struct_defs.iter().any(|known| known == inner)
}

/// The description of a declared type. `aliases` holds the alias entries.
pub(super) fn type_desc(ty: &TypeAnn, aliases: &FieldTypes) -> Option<String> {
    let inner = |ty: &TypeAnn| type_desc(ty, aliases);
    match ty {
        TypeAnn::Named(name) => {
            let key = (ALIAS.to_string(), name.clone());
            Some(aliases.get(&key).unwrap_or(name).clone())
        }
        TypeAnn::Ref { target, .. } => inner(target),
        TypeAnn::Generic { name, args } if name == "array" || name == "Vec" => {
            Some(format!("[{}", inner(args.first()?)?))
        }
        TypeAnn::Generic { name, args } if name == "map" => {
            Some(format!("{{{}", inner(args.get(1)?)?))
        }
        TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => {
            Some(format!("[{}", inner(element)?))
        }
        TypeAnn::Tuple { elements } => Some(tuple_desc(elements.iter().map(inner))),
        _ => None,
    }
}

/// The description of the type of a field. A fixed array of records in a record has none: no
/// back end places it, and the read of its element says so.
pub(super) fn field_desc(ty: &TypeAnn, aliases: &FieldTypes) -> Option<String> {
    match ty {
        TypeAnn::Array { .. } => None,
        ty => type_desc(ty, aliases),
    }
}

/// An unknown slot stays empty; a tuple inside of a tuple is not tracked.
fn tuple_desc(slots: impl Iterator<Item = Option<String>>) -> String {
    let slots: Vec<String> = slots
        .map(|slot| slot.filter(|s| !s.contains('(')).unwrap_or_default())
        .collect();
    format!("({}", slots.join(","))
}

fn known(found: Option<&String>) -> Option<String> {
    found.filter(|desc| !desc.starts_with('\0')).cloned()
}

/// The description of the value of `expr`.
fn desc_of(
    expr: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    let desc = |expr: &Node| desc_of(expr, vars, returns, field_types);
    let expr = match expr {
        Node::As { .. } if returns.before => release_0108::seen(expr)?,
        _ => expr,
    };
    // A block of one expression only: a name bound inside of a block is not in
    // `vars`, so a longer block says nothing.
    let only = |stmts: &[Node]| match stmts {
        [tail] => desc(tail),
        _ => None,
    };
    let found = match expr {
        Node::Lit(Literal::Ident(name), _) => match vars.get(&desc_key(name)) {
            // A binding of this name hides a module const, known type or not.
            Some(found) => known(Some(found)),
            None => crate::ir::module_const_type(name).and_then(|ty| type_desc(&ty, field_types)),
        },
        Node::ArrayLit { elements, .. } => {
            let mut items = elements.iter().map(desc);
            let first = items.next()??;
            return items
                .all(|item| item.as_deref() == Some(first.as_str()))
                .then(|| format!("[{first}"));
        }
        Node::Tuple { elements, .. } => return Some(tuple_desc(elements.iter().map(desc))),
        Node::Call { callee, args, span } => {
            call_type(callee, args, *span, vars, returns, field_types)
                .and_then(|ty| type_desc(&ty, field_types))
        }
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } => {
            let owner = desc(receiver)?;
            if let Some(value) = element_read(&owner, method, returns) {
                return Some(value.to_string());
            }
            // A function of the program with that name says itself what it gives.
            let values =
                method == "values" && !returns.before && returns.returns_of("map_values").is_none();
            match owner.strip_prefix('{').filter(|_| values) {
                Some(value) => return Some(format!("[{value}")),
                None => method_type(&owner, method, args, vars, returns, field_types)
                    .and_then(|ty| type_desc(&ty, field_types)),
            }
        }
        Node::FieldAccess {
            receiver, field, ..
        } => {
            // The receiver is asked for once, here and for an index: at the end of this function
            // `infer_struct` would ask for it again, and each step of a long chain would double.
            let owner = infer_struct(receiver, vars, returns, field_types)?;
            let desc = field_types.get(&(owner.clone(), field_desc_key(field)));
            let record = || known(field_types.get(&(owner, field.clone())));
            return desc.cloned().or_else(record);
        }
        Node::IndexAccess { receiver, .. } => {
            let all = desc(receiver);
            let part = all.and_then(|all| all.strip_prefix(['[', '{']).map(str::to_string));
            let record = || infer_array_element_struct(receiver, vars, returns, field_types);
            return part.or_else(|| known(record().as_ref()));
        }
        // The type that the integer pass writes beside a collection.
        Node::As { ty, .. } if !returns.before && matches!(ty, TypeAnn::Generic { .. }) => {
            type_desc(ty, field_types)
        }
        Node::Paren(inner, _) | Node::Ref { inner, .. } => return desc(inner),
        Node::Block { stmts, .. } => {
            let copy = copied(expr).and_then(|ty| type_desc(ty, field_types));
            return copy.or_else(|| only(stmts));
        }
        // All arms agree. An arm with a name may hide what `vars` knows.
        Node::Match { arms, .. } => {
            let mut items = arms.iter().map(|arm| {
                pattern_names(&arm.pattern)
                    .is_empty()
                    .then(|| desc(&arm.body))?
            });
            let first = items.next()??;
            return items
                .all(|item| item.as_deref() == Some(first.as_str()))
                .then_some(first);
        }
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let first = only(then_branch)?;
            return (only(else_branch.as_ref()?)? == first).then_some(first);
        }
        _ => None,
    };
    found.or_else(|| known(infer_struct(expr, vars, returns, field_types).as_ref()))
}

/// The part that `method` of a list or a map with the description `owner` gives, unless an
/// `impl` of the program has a method of that name.
fn element_read<'d>(owner: &'d str, method: &str, returns: &Callees) -> Option<&'d str> {
    let (kind, part) = match owner.strip_prefix('[') {
        Some(element) => ("array", element),
        None => ("map", owner.strip_prefix('{')?),
    };
    let gives = match method {
        "get" => kind == "map" || !returns.before,
        "pop" | "remove" => kind == "array" && !returns.before,
        "get_or" => kind == "map" && !returns.before && returns.returns_of("map_get_or").is_none(),
        _ => false,
    };
    (gives && returns.impl_meant(kind, method).is_none()).then_some(part)
}

/// The description of what `receiver.method(..)` reads out of a list or a map.
pub(super) fn read_of(
    receiver: &Node,
    method: &str,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    let owner = desc_of(receiver, vars, returns, field_types).filter(|_| !returns.before)?;
    element_read(&owner, method, returns).map(str::to_string)
}

/// The description of the element of the collection `expr`.
pub(super) fn element_of(
    expr: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    let all = desc_of(expr, vars, returns, field_types)?;
    all.strip_prefix('[').map(str::to_string)
}

/// What a `let` or a parameter proves about the type of its name. Read before
/// the older name is replaced, installed by [`install`].
pub(super) fn facts(
    ann: Option<&TypeAnn>,
    value: Option<&Node>,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    ann.and_then(|ty| type_desc(ty, field_types))
        .or_else(|| desc_of(value?, vars, returns, field_types))
}

pub(super) fn install(name: &str, desc: Option<String>, out: &mut ScopeMap<String>) {
    let desc = desc.unwrap_or_else(|| NON_AGGREGATE_BINDING.to_string());
    out.insert(desc_key(name), desc);
}

/// An assignment keeps the type of its name: what was known stays when the new
/// value does not say it again.
pub(super) fn facts_of_assignment(
    name: &str,
    value: &Node,
    vars: &ScopeMap<String>,
    returns: &Callees,
    field_types: &FieldTypes,
) -> Option<String> {
    facts(None, Some(value), vars, returns, field_types)
        .or_else(|| known(vars.get(&desc_key(name))))
}

/// Bind `name` anew to a value with the description `desc`.
pub(super) fn bind(
    name: &str,
    desc: Option<&str>,
    struct_defs: &[String],
    out: &mut ScopeMap<String>,
) {
    let element = desc.and_then(|desc| desc.strip_prefix('['));
    let struct_or_unknown = |desc: Option<&str>| {
        desc.filter(|desc| struct_defs.iter().any(|known| known == desc))
            .unwrap_or(NON_AGGREGATE_BINDING)
            .to_string()
    };
    out.insert(name.to_string(), struct_or_unknown(desc));
    out.insert(fixed_array_element_key(name), struct_or_unknown(element));
    install(name, desc.map(str::to_string), out);
}

/// Bind the names of a tuple `let` to the slots of its value.
pub(super) fn bind_tuple(
    names: &[String],
    value: &Node,
    struct_defs: &[String],
    returns: &Callees,
    field_types: &FieldTypes,
    out: &mut ScopeMap<String>,
) {
    let tuple = desc_of(value, out, returns, field_types).unwrap_or_default();
    let mut slots = tuple.strip_prefix('(').unwrap_or_default().split(',');
    for name in names {
        let slot = slots.next().filter(|slot| !slot.is_empty());
        bind(name, slot, struct_defs, out);
    }
}
