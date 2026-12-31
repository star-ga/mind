// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `type A = B; type B = A;` names no type. A module that uses such a name is refused at the
//! alias; an alias that nothing names stays accepted.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use super::{Pretty, TYPE_ERR_CODE, diag_from_span, nerve_walk::walk};
use crate::ast::{Module, Node, Span, TypeAnn};

type Aliases<'a> = BTreeMap<&'a str, (&'a TypeAnn, Span)>;

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let (mut aliases, mut shared) = (Aliases::new(), BTreeSet::new());
    collect(&module.items, &mut aliases, &mut shared);
    // The modules of a file share this table: a name that two declarations have is not judged.
    // `type A = A` beside an imported `A` gives that type on under its own name.
    aliases.retain(|name, (target, _)| {
        let mut held = Vec::new();
        inline_names(target, &mut held);
        !(shared.contains(name) || held.contains(name) && imported_type(module, name))
    });
    let mut looped: BTreeMap<&str, (String, Span)> = aliases
        .iter()
        .filter_map(|(name, (_, span))| Some((*name, (way(name, &aliases)?, *span))))
        .collect();
    if looped.is_empty() {
        return;
    }
    for item in &module.items {
        walk(item, &mut |node| {
            if looped.is_empty() {
                return;
            }
            let (types, own): (Vec<&TypeAnn>, &[String]) = match node {
                Node::FnDef(fd, _) => {
                    let types = fd.params.iter().map(|p| &p.ty).chain(&fd.ret_type);
                    (types.collect(), &fd.type_params)
                }
                Node::Let { ann, .. } => (ann.iter().collect(), &[]),
                Node::Const { ty, .. } => (ty.iter().collect(), &[]),
                Node::As { ty, .. } => (vec![ty], &[]),
                Node::StructDef { fields, .. } => (fields.iter().map(|f| &f.ty).collect(), &[]),
                Node::EnumDef { variants, .. } => {
                    (variants.iter().flat_map(|v| &v.payload).collect(), &[])
                }
                _ => return,
            };
            for ty in types {
                names(ty, &mut |name| {
                    if own.iter().any(|param| param == name) {
                        return;
                    }
                    if let Some((way, span)) = looped.remove(name) {
                        let message = format!(
                            "type alias `{name}` is defined through itself: {way}; \
                             give one of these aliases a type"
                        );
                        errors.push(diag_from_span(src, file, message, span, TYPE_ERR_CODE));
                    }
                });
            }
        });
    }
}

/// Can an import of `module` give a type with the name `name`? Where the types of the project
/// are not known, each import can.
#[cfg(feature = "cross-module-imports")]
fn imported_type(module: &Module, name: &str) -> bool {
    let imports = crate::qualified_enums::module_imports(module);
    let current = crate::qualified_enums::current_module_path();
    let declared = crate::ir::with_global_enums(|global| {
        imports.iter().any(|from| {
            let spelled = format!("{from}.{name}");
            let known = &global.qualified;
            known.source_type_is_visible(&spelled, &imports, current.as_deref())
        })
    });
    declared
        || !imports.is_empty() && crate::project::active_module_table::with(|table| table.is_none())
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported_type(module: &Module, _name: &str) -> bool {
    module
        .items
        .iter()
        .any(|item| matches!(item, Node::Import { .. }))
}

/// [`check`] for the harness of `mindc test`, which runs a module without the type check.
pub(crate) fn refuse(module: &Module, src: &str) -> Result<(), String> {
    let mut found = Vec::new();
    check(module, src, None, &mut found);
    match found.first() {
        Some(report) => Err(crate::diagnostics::render(src, report)),
        None => Ok(()),
    }
}

/// Is `found` the report of an alias or of a constant that is defined through itself? `mindc test`
/// keeps it from the type check of each module of a project.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn through_itself(found: &Pretty) -> bool {
    found.code == TYPE_ERR_CODE && found.message.contains(" is defined through itself: ")
}

fn collect<'a>(items: &'a [Node], aliases: &mut Aliases<'a>, shared: &mut BTreeSet<&'a str>) {
    for item in items {
        match item {
            Node::TypeAlias {
                name, target, span, ..
            } => {
                if aliases.insert(name, (target, *span)).is_some() {
                    shared.insert(name);
                }
            }
            Node::StructDef { name, .. } | Node::EnumDef { name, .. } => {
                shared.insert(name);
            }
            Node::Block { stmts, .. } => collect(stmts, aliases, shared),
            _ => {}
        }
    }
}

/// The names from `name` to the one that comes again, when each step is an alias that the target
/// is, or holds in a fixed array, a slice, a borrow, a tuple, an `Option` or a `Result`. A list,
/// a map and a function type are handles: a name that comes again through one of them is left.
fn way(name: &str, aliases: &Aliases<'_>) -> Option<String> {
    let mut path = vec![name];
    again(&mut path, aliases, &mut BTreeSet::new()).then(|| {
        let path: Vec<_> = path.iter().map(|name| format!("`{name}`")).collect();
        path.join(" -> ")
    })
}

fn again<'a>(path: &mut Vec<&'a str>, aliases: &Aliases<'a>, done: &mut BTreeSet<&'a str>) -> bool {
    let Some((target, _)) = path.last().and_then(|name| aliases.get(name)) else {
        return false;
    };
    let mut held = Vec::new();
    inline_names(target, &mut held);
    for next in held {
        if !aliases.contains_key(next) {
            continue;
        }
        if path.contains(&next) {
            path.push(next);
            return true;
        }
        if done.insert(next) {
            path.push(next);
            if again(path, aliases, done) {
                return true;
            }
            path.pop();
        }
    }
    false
}

/// Each name whose value stands inside of a value of `ty`.
fn inline_names<'a>(ty: &'a TypeAnn, found: &mut Vec<&'a str>) {
    match ty {
        TypeAnn::Named(name) => found.push(name),
        TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => {
            inline_names(element, found);
        }
        TypeAnn::Ref { target, .. } => inline_names(target, found),
        TypeAnn::Generic { name, args } if matches!(name.as_str(), "Option" | "Result") => {
            args.iter().for_each(|ty| inline_names(ty, found));
        }
        TypeAnn::Tuple { elements } => elements.iter().for_each(|ty| inline_names(ty, found)),
        _ => {}
    }
}

/// Each name of a type that `ty` holds.
pub(crate) fn names<'a>(ty: &'a TypeAnn, found: &mut impl FnMut(&'a str)) {
    match ty {
        TypeAnn::Named(name) => found(name),
        TypeAnn::Slice { element, .. }
        | TypeAnn::Array { element, .. }
        | TypeAnn::SparseTensor { element, .. } => names(element, found),
        TypeAnn::Ref { target, .. } => names(target, found),
        TypeAnn::RawPtr { pointee, .. } => names(pointee, found),
        TypeAnn::Generic { args, .. } => args.iter().for_each(|ty| names(ty, found)),
        TypeAnn::Tuple { elements } => elements.iter().for_each(|ty| names(ty, found)),
        TypeAnn::FnPtr { params, ret } => {
            params.iter().for_each(|ty| names(ty, found));
            ret.iter().for_each(|ty| names(ty, found));
        }
        _ => {}
    }
}
