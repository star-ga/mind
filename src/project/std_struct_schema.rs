// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Struct schemas as lowering records them, and the bundled std structs'.
//!
//! A project build gives lowering the schema of every struct in the project
//! and the bundled std through the whole-project registry
//! (`build_global_enums`). A single translation unit has no registry, so it
//! reads a std struct's schema from `bundled_struct_schema` instead. Both
//! build each schema with `struct_schema` from the same bundled sources, so
//! the two paths cannot disagree about a std layout.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::ast::{Field, Node, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;

/// One struct's lowering schema: field names and field types in declaration
/// order, each type resolved through the declaring module's aliases.
pub(crate) type StructSchema = (Vec<String>, Vec<TypeAnn>);

/// The schema of one `StructDef` whose module has `aliases`.
pub(crate) fn struct_schema(fields: &[Field], aliases: &LocalTypeAliases) -> StructSchema {
    (
        fields.iter().map(|f| f.name.clone()).collect(),
        fields.iter().map(|f| aliases.resolve(&f.ty)).collect(),
    )
}

/// Find the structs whose bare name has several layouts in the project, and write the owner
/// into every struct field that names one, so a chained read uses the layout of its owner.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn own_layouts(enums: &mut crate::ir::GlobalEnums) {
    let bare = |key: &str| {
        key.rsplit_once('.')
            .map_or(key, |(_, tail)| tail)
            .to_string()
    };
    let user = |key: &&String| !key.starts_with("std.");
    let several: std::collections::BTreeSet<String> = enums
        .qualified_structs
        .iter()
        .filter(|(key, schema)| enums.structs.get(&bare(key)) != Some(*schema))
        .map(|(key, _)| bare(key))
        .collect();
    let keys = enums.qualified_structs.keys().filter(user);
    let owned = keys.filter(|key| several.contains(&bare(key))).cloned();
    enums.owned_layouts = owned.collect();
    if enums.owned_layouts.is_empty() {
        return;
    }
    for (key, schema) in &mut enums.qualified_structs {
        let module = key.rsplit_once('.').map_or("", |(module, _)| module);
        let types = schema.1.iter();
        let imports = enums.qualified.module_imports.get(module);
        let imports = imports.map_or(&[][..], Vec::as_slice);
        let types = types.map(|ty| own_type(&enums.owned_layouts, module, imports, ty));
        let owned = (schema.0.clone(), types.collect());
        if let Some(last) = enums.structs.get_mut(&bare(key)).filter(|s| *s == schema) {
            *last = owned.clone();
        }
        *schema = owned;
    }
}

/// `ty`, written in `module`, with the owner of each struct of `layouts` that it names: the
/// module itself, else the one import that declares the struct.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn own_type(
    layouts: &std::collections::BTreeSet<String>,
    module: &str,
    imports: &[String],
    ty: &TypeAnn,
) -> TypeAnn {
    let own = |ty: &TypeAnn| own_type(layouts, module, imports, ty);
    match ty {
        TypeAnn::Named(name) => {
            let of = |owner: &String| {
                let key = format!("{owner}.{name}");
                [format!("crate.{key}"), key]
                    .into_iter()
                    .find(|key| layouts.contains(key))
            };
            let own = Some(format!("{module}.{name}")).filter(|key| layouts.contains(key));
            let key = own.or_else(|| {
                let mut found = imports.iter().filter_map(of);
                found
                    .next()
                    .filter(|first| found.all(|other| other == *first))
            });
            TypeAnn::Named(key.unwrap_or_else(|| name.clone()))
        }
        TypeAnn::Ref { mutable, target } => TypeAnn::Ref {
            mutable: *mutable,
            target: Box::new(own(target)),
        },
        TypeAnn::Slice { mutable, element } => TypeAnn::Slice {
            mutable: *mutable,
            element: Box::new(own(element)),
        },
        TypeAnn::Array { element, length } => TypeAnn::Array {
            element: Box::new(own(element)),
            length: *length,
        },
        TypeAnn::Generic { name, args } => TypeAnn::Generic {
            name: name.clone(),
            args: args.iter().map(own).collect(),
        },
        TypeAnn::Tuple { elements } => TypeAnn::Tuple {
            elements: elements.iter().map(own).collect(),
        },
        other => other.clone(),
    }
}

/// The schema of the bundled std struct `name`, as the whole-project registry
/// records it: every std module, `module { … }` blocks transparent, the last
/// declaration of a name wins. Built once per process, like
/// `bundled_std_fn_signatures`.
pub(crate) fn bundled_struct_schema(name: &str) -> Option<&'static StructSchema> {
    static CACHE: OnceLock<BTreeMap<String, StructSchema>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mut schemas = BTreeMap::new();
            for (_, module) in super::stdlib::parsed_stdlib_modules() {
                let aliases = LocalTypeAliases::new(&module.items);
                collect(&module.items, &aliases, &mut schemas);
            }
            schemas
        })
        .get(name)
}

fn collect(items: &[Node], aliases: &LocalTypeAliases, out: &mut BTreeMap<String, StructSchema>) {
    for item in items {
        match item {
            Node::StructDef { name, fields, .. } => {
                out.insert(name.clone(), struct_schema(fields, aliases));
            }
            Node::Block { stmts, .. } => collect(stmts, aliases, out),
            _ => {}
        }
    }
}

#[cfg(all(test, feature = "cross-module-imports"))]
mod tests {
    use super::*;

    /// Every bundled std struct has the same schema on both paths.
    #[test]
    fn bundled_struct_schemas_equal_the_project_registry() {
        let parsed = super::super::stdlib::parsed_stdlib_modules();
        let registry = super::super::build_global_enums(&parsed);
        assert!(
            registry.structs.contains_key("String"),
            "the bundled std must declare String"
        );
        for (name, schema) in &registry.structs {
            assert_eq!(
                bundled_struct_schema(name),
                Some(schema),
                "bundled schema of std struct {name} differs from the project registry"
            );
        }
        let names = bundled_struct_schema("String").map(|(names, _)| names.as_slice());
        assert_eq!(
            names,
            Some(["addr", "len", "cap"].map(String::from).as_slice())
        );
    }
}
