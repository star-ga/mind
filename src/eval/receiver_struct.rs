// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The struct type of a receiver from what the names of the scope hold: a name, a field of a
//! struct value that is a struct, and an element of a list whose elements are structs.

use super::super::{HashMap, struct_key_for};
use crate::ast::{Literal, Node, TypeAnn};
use crate::ir::IRModule;

/// The key of the struct that `receiver` is a value of; `None` when it is no known struct.
pub(in crate::eval::lower) fn receiver_struct_type(
    receiver: &Node,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
) -> Option<String> {
    let known = |name: &str| {
        let key = struct_key_for(ir, name);
        ir.struct_defs.contains_key(key).then(|| key.to_string())
    };
    match receiver {
        Node::Lit(Literal::Ident(v), _) => known(struct_env.get(v)?),
        Node::FieldAccess {
            receiver, field, ..
        } => match field_of(receiver, field, ir, struct_env)? {
            TypeAnn::Named(name) => known(name),
            _ => None,
        },
        Node::IndexAccess { receiver, .. } => match &**receiver {
            Node::Lit(Literal::Ident(v), _) => known(struct_env.get(&format!("__elem__{v}"))?),
            Node::FieldAccess {
                receiver, field, ..
            } => match field_of(receiver, field, ir, struct_env)? {
                TypeAnn::Generic { name, args } if name == "array" => match args.first()? {
                    TypeAnn::Named(name) => known(name),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// The declared type of the field `field` of the struct value `base`.
fn field_of<'i>(
    base: &Node,
    field: &str,
    ir: &'i IRModule,
    struct_env: &HashMap<String, String>,
) -> Option<&'i TypeAnn> {
    let owner = receiver_struct_type(base, ir, struct_env)?;
    let at = ir
        .struct_defs
        .get(&owner)?
        .iter()
        .position(|f| f == field)?;
    ir.struct_field_types.get(&owner)?.get(at)
}
