// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The struct type of a receiver from what the names of the scope hold: a name, a field of a
//! struct value that is a struct, and an element of a list whose elements are structs.

use super::super::{ScopeMap, struct_key_for};
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::struct_resolver::release_0108;
use crate::ir::IRModule;

/// The key of the struct that `receiver` is a value of; `None` when it is no known struct.
pub(in crate::eval::lower) fn receiver_struct_type(
    receiver: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
) -> Option<String> {
    let known = |name: &str| {
        let key = struct_key_for(ir, name);
        ir.struct_defs.contains_key(key).then(|| key.to_string())
    };
    let of_type = |ty: &TypeAnn| match ty {
        TypeAnn::Named(name) => known(name),
        _ => None,
    };
    let field_type = |base: &Node, field: &str| {
        let owner = receiver_struct_type(base, ir, struct_env)?;
        let at = ir
            .struct_defs
            .get(&owner)?
            .iter()
            .position(|f| f == field)?;
        ir.struct_field_types.get(&owner)?.get(at)
    };
    match receiver {
        Node::Lit(Literal::Ident(v), _) => known(struct_env.get(v)?),
        Node::FieldAccess {
            receiver, field, ..
        } => of_type(field_type(receiver, field)?),
        Node::IndexAccess { .. } if release_0108::is_on() => None,
        Node::IndexAccess { receiver, .. } => match &**receiver {
            Node::Lit(Literal::Ident(v), _) => known(struct_env.get(&format!("__elem__{v}"))?),
            Node::FieldAccess {
                receiver, field, ..
            } => match field_type(receiver, field)? {
                TypeAnn::Generic { name, args } if name == "array" => of_type(args.first()?),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// The same for a field that the table of receivers does not know: release 0.10.8 asked the table
/// alone.
pub(in crate::eval::lower) fn by_names(
    receiver: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
) -> Option<String> {
    (!release_0108::is_on()).then(|| receiver_struct_type(receiver, ir, struct_env))?
}

/// Is `receiver` a plain name without a value here? A `let` outside of a function is seen by none,
/// and no constant and no variant has the name.
pub(in crate::eval::lower) fn is_unbound(
    receiver: &Node,
    ir: &IRModule,
    env: &ScopeMap<crate::ir::ValueId>,
) -> bool {
    let Node::Lit(Literal::Ident(name), _) = receiver else {
        return false;
    };
    let plain = !name.contains([':', '.', '#']) && !name.starts_with("__");
    let elsewhere = || {
        crate::ir::module_const_value(name).is_some()
            || crate::ir::project_consts::project_const_value(name).is_some()
            || !matches!(
                super::super::resolve_bare_variant(&ir.enum_variant_tags, name),
                super::super::BareVariant::Unknown
            )
    };
    plain && !env.contains_key(name) && !elsewhere()
}
