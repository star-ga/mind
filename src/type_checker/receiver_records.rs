// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The record of a method call's receiver against the first parameter of `{type}_{method}`.
//!
//! One pass over the whole tree of a file, so that no place of a call is left out: a block of a
//! match arm, a field of a struct literal, an element of an array. The records and the functions
//! are those of the file and those that it imports.

use std::collections::{BTreeMap, BTreeSet};

use super::receiver_types::declared_types;
use super::struct_bindings::{StructFields, collect_struct_names};
use super::{Pretty, TYPE_ERR_CODE, diag_from_span, nerve_walk};
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::callees::Callees;
use crate::eval::type_aliases::LocalTypeAliases;

/// What a method call needs of a function: its generic names and its parameter types.
type Signature = (Vec<String>, Vec<TypeAnn>);

/// Refuse each `value.method()` whose `{type}_{method}` takes another record than the value.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    let mut calls = Vec::new();
    let mut local: BTreeMap<&str, Signature> = BTreeMap::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::MethodCall {
                method, args, span, ..
            } => calls.push((method.as_str(), args.len(), *span)),
            Node::FnDef(def, _) => {
                let params = def.params.iter().map(|p| p.ty.clone()).collect();
                local.insert(def.name.as_str(), (def.type_params.clone(), params));
            }
            _ => {}
        });
    }
    let mut records = StructFields::new();
    collect_struct_names(&module.items, &mut records);
    let no_records = records.is_empty()
        && crate::ir::with_global_enums(|g| g.structs.is_empty() && g.qualified_structs.is_empty());
    if calls.is_empty() || no_records {
        return;
    }
    let types = crate::eval::struct_resolver::build_field_access_types(module);
    let aliases = LocalTypeAliases::new(&module.items);
    for (method, args, span) in calls {
        let Some(of) = types.get(&span) else {
            continue;
        };
        let mangled = format!("{}_{}", of.to_lowercase(), method);
        let Some((generics, params)) = local
            .get(mangled.as_str())
            .cloned()
            .or_else(|| imported(&mangled))
        else {
            continue;
        };
        if params.len() != args + 1 || (args == 0 && has_field(&records, of, method)) {
            continue;
        }
        let mut first = aliases.resolve_with_imports(&params[0]);
        while let TypeAnn::Ref { target, .. } = first {
            first = *target;
        }
        let TypeAnn::Named(name) = first else {
            continue;
        };
        let other = !generics.contains(&name)
            && bare(&name) != bare(of)
            && is_record(&records, of)
            && is_record(&records, &name)
            // A method of a value of std does not call `mangled`.
            && Callees::std_params_of(of, method, |n| declared_types(module).contains(n)).is_none();
        if other {
            let message = format!(
                "`{method}` is called on a `{of}`, but the first parameter of `{mangled}` is a `{name}`"
            );
            errs.push(diag_from_span(src, file, message, span, TYPE_ERR_CODE));
        }
    }
}

fn bare(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

#[cfg(feature = "cross-module-imports")]
fn imported(name: &str) -> Option<Signature> {
    super::cm_lookup_fn(name).map(|f| (f.type_params, f.param_types))
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported(_name: &str) -> Option<Signature> {
    None
}

/// Is `name` a struct of this file or of a file of the project?
fn is_record(local: &BTreeMap<String, impl Sized>, name: &str) -> bool {
    let name = bare(name);
    local.contains_key(name)
        || crate::ir::with_global_enums(|g| {
            let mut known = g.structs.keys().chain(g.qualified_structs.keys());
            known.any(|key| bare(key) == name)
        })
}

/// A field that is called is not a method.
fn has_field(local: &StructFields, of: &str, field: &str) -> bool {
    let name = bare(of);
    let written: BTreeSet<&str> = local
        .get(name)
        .map(|fields| fields.iter().map(|(n, _)| n.as_str()).collect())
        .unwrap_or_default();
    written.contains(field)
        || crate::ir::with_global_enums(|g| {
            let mut known = g.structs.iter().chain(&g.qualified_structs);
            known.any(|(key, (names, _))| bare(key) == name && names.iter().any(|n| n == field))
        })
}
