// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Declared types and compatibility checks for collection-owner storage slots.

use std::collections::BTreeMap;

use crate::ast::{Node, TypeAnn};
use crate::diagnostics::Diagnostic;

use super::{COLLECTION_OWNER_ASSIGN_CODE, Env, provenance, report};

pub(crate) type StructFieldTypes = BTreeMap<(String, String), TypeAnn>;

/// The field types that the registry of the program keeps.
fn global_struct_field_types() -> StructFieldTypes {
    crate::ir::with_global_enums(|global| {
        let table = global.field_types.get_or_init(|| read_field_types(global));
        debug_assert!(*table == read_field_types(global), "stale field types");
        table.clone()
    })
}

fn read_field_types(global: &crate::ir::GlobalEnums) -> StructFieldTypes {
    let mut table = StructFieldTypes::new();
    for (owner, (names, types)) in global.structs.iter().chain(&global.qualified_structs) {
        for (name, ty) in names.iter().zip(types) {
            table.insert((owner.clone(), name.clone()), ty.clone());
        }
    }
    // The named parts of a variant are the fields of `E::F`.
    #[cfg(feature = "cross-module-imports")]
    for (variant, names) in &global.qualified.struct_field_names {
        let types = global.qualified.payload_types.get(variant);
        for (name, ty) in names.iter().zip(types.into_iter().flatten()) {
            table.insert((variant.clone(), name.clone()), ty.clone());
        }
    }
    table
}

fn collect_local_structs<'a>(
    items: &'a [Node],
    structs: &mut Vec<(String, Vec<(&'a str, &'a TypeAnn)>)>,
) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => {
                let fields = fields.iter().map(|f| (&*f.name, &f.ty)).collect();
                structs.push((name.clone(), fields));
            }
            Node::EnumDef { name, variants, .. } => {
                let named = variants.iter().filter(|v| !v.field_names.is_empty());
                structs.extend(named.map(|v| {
                    let names = v.field_names.iter().map(String::as_str);
                    let parts = names.zip(&v.payload).collect();
                    (format!("{name}::{}", v.name), parts)
                }));
            }
            Node::Block { stmts, .. } => collect_local_structs(stmts, structs),
            _ => {}
        }
    }
}

pub(crate) fn struct_field_types(
    items: &[Node],
    inherited: Option<&std::rc::Rc<StructFieldTypes>>,
) -> std::rc::Rc<StructFieldTypes> {
    let mut local = Vec::new();
    collect_local_structs(items, &mut local);
    if local.is_empty() {
        return inherited
            .map(std::rc::Rc::clone)
            .unwrap_or_else(|| std::rc::Rc::new(global_struct_field_types()));
    }
    let aliases = crate::eval::type_aliases::LocalTypeAliases::new(items);

    let mut table = inherited
        .map(|fields| fields.as_ref().clone())
        .unwrap_or_else(global_struct_field_types);
    for (owner, fields) in local {
        // The fields of one owner stand side by side.
        let fields_of = table.range((owner.clone(), String::new())..);
        let fields_of = fields_of.take_while(|((known_owner, _), _)| *known_owner == owner);
        let gone: Vec<_> = fields_of.map(|(key, _)| key.clone()).collect();
        gone.iter().for_each(|key| drop(table.remove(key)));
        for (field, ty) in fields {
            table.insert((owner.clone(), field.to_string()), aliases.resolve(ty));
        }
    }
    std::rc::Rc::new(table)
}

fn display_type(ty: &TypeAnn) -> String {
    match ty {
        TypeAnn::ScalarI32 => "i32".to_string(),
        TypeAnn::ScalarI64 => "i64".to_string(),
        TypeAnn::ScalarU32 => "u32".to_string(),
        TypeAnn::ScalarF32 => "f32".to_string(),
        TypeAnn::ScalarF64 => "f64".to_string(),
        TypeAnn::ScalarBool => "bool".to_string(),
        TypeAnn::Named(name) => name.clone(),
        TypeAnn::Generic { name, args } => format!(
            "{name}<{}>",
            args.iter().map(display_type).collect::<Vec<_>>().join(", ")
        ),
        TypeAnn::Array { element, length } => format!("[{}; {length}]", display_type(element)),
        TypeAnn::Slice { mutable, element } => format!(
            "&{}[{}]",
            if *mutable { "mut " } else { "" },
            display_type(element)
        ),
        TypeAnn::Ref { mutable, target } => format!(
            "&{}{}",
            if *mutable { "mut " } else { "" },
            display_type(target)
        ),
        TypeAnn::Tuple { elements } => format!(
            "({})",
            elements
                .iter()
                .map(display_type)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => format!("{ty:?}"),
    }
}

pub(super) fn check(
    target: Option<TypeAnn>,
    value: &Node,
    context: &str,
    env: &Env,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    let Some(target) = target.filter(provenance::is_collection_owner_type) else {
        return;
    };
    if provenance::compatible_collection_owner_source(&target, value, env) {
        return;
    }
    let expected = display_type(&target);
    let actual = provenance::expr_type(value, env)
        .as_ref()
        .map(display_type)
        .map(|ty| format!("`{ty}`"))
        .unwrap_or_else(|| "a scalar, status, or unproven value".to_string());
    report(
        errs,
        src,
        file,
        format!(
            "assignment to {context} expects `{expected}`, but the right-hand side is {actual}; collection owners may only be replaced by a value of the same declared collection type"
        ),
        value.span(),
        COLLECTION_OWNER_ASSIGN_CODE,
    );
}
