// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An item without `pub` is an item of its own file. A program that uses one of another file gets
//! the value of that item in this release, and the warning `private_item` at the first use of each
//! name. It refuses nothing.
//
// shortcut: the head of `F { .. }`, an alias of another file, is the struct behind it here, so only
// a type annotation names that alias; upgrade when the tree keeps the written head. Rust today; the
// MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeSet;

use super::nerve_walk::walk;
use crate::ast::{Literal, Module, Node, Pattern, SourceSpelling, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, PRIVATE_ITEM_CODE, Severity};
use crate::project::active_module_table::{self as table, QualifiedFn, owned_consts};
use crate::project::module_table::ModuleTable;
use crate::qualified_enums::canonical_module;

/// Is `name` an item without `pub` of `of`, a module of the program?
fn kept(of: &str, name: &str) -> bool {
    !of.starts_with("std.")
        && (table::with(|t| t.is_some_and(|t| t.is_unshown(of, name)))
            || crate::ir::with_global_enums(|g| g.qualified.is_private(&format!("{of}.{name}"))))
}

/// The names that the file gives to its items and to its values.
fn own_names(items: &[Node]) -> BTreeSet<&str> {
    fn of_pattern<'a>(pattern: &'a Pattern, out: &mut BTreeSet<&'a str>) {
        match pattern {
            Pattern::Ident(name) => _ = out.insert(name),
            Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| of_pattern(p, out)),
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, p)| of_pattern(p, out));
            }
            Pattern::Tuple(parts) => parts.iter().for_each(|p| of_pattern(p, out)),
            _ => {}
        }
    }
    let mut out = BTreeSet::new();
    for item in items {
        walk(item, &mut |node| match node {
            Node::FnDef(f, _) => {
                out.insert(f.name.as_str());
                out.extend(f.type_params.iter().map(String::as_str));
                out.extend(f.params.iter().map(|p| p.name.as_str()));
            }
            Node::Closure(c, _) => out.extend(c.params.iter().map(|p| p.name.as_str())),
            Node::Let { name, .. }
            | Node::Const { name, .. }
            | Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. }
            | Node::For { var: name, .. }
            | Node::ForEach { var: name, .. } => _ = out.insert(name),
            Node::LetTuple { names, .. } => out.extend(names.iter().map(String::as_str)),
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.as_str())),
            Node::Match { arms, .. } => {
                arms.iter()
                    .for_each(|arm| of_pattern(&arm.pattern, &mut out));
            }
            _ => {}
        });
    }
    out
}

/// A name that a program writes: the word before it, the name, and the place.
type Written<'a> = (Option<&'a str>, &'a str, Span);

fn written(path: &str, span: Span) -> Written<'_> {
    let head = path.split("::").next().unwrap_or(path);
    match head.rsplit_once('.') {
        Some((word, name)) => (Some(word), name, span),
        None => (None, head, span),
    }
}

/// Give `f` each name that the type `ty` writes.
fn of_type<'a>(ty: &'a TypeAnn, span: Span, f: &mut dyn FnMut(Written<'a>)) {
    match ty {
        TypeAnn::Named(name) => f(written(name, span)),
        TypeAnn::Slice { element: part, .. }
        | TypeAnn::Array { element: part, .. }
        | TypeAnn::Ref { target: part, .. } => of_type(part, span, f),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter().for_each(|part| of_type(part, span, f));
        }
        _ => {}
    }
}

/// Give `f` the enum of each variant that `pattern` writes with it.
fn of_pattern<'a>(pattern: &'a Pattern, span: Span, f: &mut dyn FnMut(Written<'a>)) {
    match pattern {
        Pattern::EnumVariant { path, args } => {
            path.contains("::").then(|| f(written(path, span)));
            args.iter().for_each(|part| of_pattern(part, span, f));
        }
        Pattern::EnumStruct { path, fields } => {
            path.contains("::").then(|| f(written(path, span)));
            fields
                .iter()
                .for_each(|(_, part)| of_pattern(part, span, f));
        }
        Pattern::Tuple(parts) => parts.iter().for_each(|part| of_pattern(part, span, f)),
        _ => {}
    }
}

/// Give `f` each name of `node` itself, without its parts: a call, a literal, a value, the types
/// that it writes and the variants of its patterns.
fn used<'a>(node: &'a Node, f: &mut dyn FnMut(Written<'a>)) {
    match node {
        Node::Call {
            callee: path, span, ..
        }
        | Node::StructLit {
            name: path, span, ..
        }
        | Node::Lit(Literal::Ident(path), span) => f(written(path, *span)),
        Node::Let {
            ann: Some(ty),
            span,
            ..
        }
        | Node::Const {
            ty: Some(ty), span, ..
        }
        | Node::TypeAlias {
            target: ty, span, ..
        }
        | Node::As { ty, span, .. } => of_type(ty, *span, f),
        Node::FnDef(def, span) => {
            def.params.iter().for_each(|p| of_type(&p.ty, p.span, f));
            def.ret_type.iter().for_each(|ty| of_type(ty, *span, f));
        }
        Node::Closure(def, span) => {
            def.params.iter().for_each(|p| of_type(&p.ty, p.span, f));
            def.ret_type.iter().for_each(|ty| of_type(ty, *span, f));
        }
        Node::StructDef { fields, span, .. } => {
            fields.iter().for_each(|part| of_type(&part.ty, *span, f));
        }
        Node::EnumDef { variants, span, .. } => {
            let parts = variants.iter().flat_map(|v| &v.payload);
            parts.for_each(|ty| of_type(ty, *span, f));
        }
        Node::Match { arms, .. } => {
            (arms.iter()).for_each(|arm| of_pattern(&arm.pattern, arm.span, f));
        }
        _ => {}
    }
}

/// The module of the reference at `span` to `name`, where the program writes one before it.
fn named_owner(span: Span, name: &str) -> Option<String> {
    match table::lookup_qualified_fn(span, name) {
        QualifiedFn::Found(owner, _) => Some(owner),
        _ => table::qualified_owner(span)?,
    }
}

/// Has `module` the item `name`, and is it a function?
fn has(module: &str, name: &str) -> Option<bool> {
    let function = |t: &ModuleTable| {
        let found = t.get(module)?;
        Some(found.exported_fns.iter().any(|f| f.name == name))
    };
    let function = table::with(|t| t.and_then(function)) == Some(true);
    let of_type = || {
        let source = format!("{module}.{name}");
        crate::ir::with_global_enums(|g| g.qualified.is_declared(&source))
    };
    let known = function || table::exports(module, name) == Some(true) || of_type();
    known.then_some(function)
}

/// The module of the program that declares what `name` means behind `word`: that of the item
/// `use a.name`, the one of the function that a call takes, the one import that has the name, else,
/// for a bare name, the one file of the program that has it.
fn owner_of(word: Option<&str>, name: &str, imports: &[String]) -> Option<String> {
    let one = |mut found: Vec<&String>| found.pop().filter(|_| found.is_empty()).cloned();
    if let Some(word) = word {
        let of = |m: &&String| *m == word || m.rsplit('.').next() == Some(word);
        let named = imports.iter().filter(of);
        return one(named.filter(|m| has(m, name).is_some()).collect());
    }
    let items = imports.iter().filter_map(|path| path.rsplit_once('.'));
    let mut items = items.filter(|(module, item)| *item == name && has(module, name).is_some());
    if let Some((module, _)) = items.next() {
        return Some(module.to_string());
    }
    let here = crate::qualified_enums::current_module_path();
    let function = table::lookup_visible_fn_owned(here.as_deref(), name);
    if let Some((owner, _)) = function {
        return owner;
    }
    // A function that no call takes here hides behind a name of the language.
    let found: Vec<&String> = imports.iter().filter(|m| has(m, name).is_some()).collect();
    if !found.is_empty() {
        return one(found).filter(|module| has(module, name) == Some(false));
    }
    crate::ir::with_global_enums(|g| g.qualified.lone_owner(name))
        .or_else(|| owned_consts::lone_owner(name))
}

/// The name of `item`, a declaration without `pub`.
fn private<'a>(item: &'a Node, spelling: &SourceSpelling) -> Option<&'a str> {
    match item {
        Node::FnDef(f, _) if !f.is_pub => Some(&f.name),
        Node::StructDef { name, is_pub, .. } | Node::EnumDef { name, is_pub, .. } if !is_pub => {
            Some(name)
        }
        Node::Const { name, .. } | Node::TypeAlias { name, .. } if !spelling.is_pub(item) => {
            Some(name)
        }
        _ => None,
    }
}

/// The first use outside of its `module` block of each item that the block declares without `pub`.
fn of_blocks(module: &Module) -> Vec<(&str, Span)> {
    let items = &module.items;
    let mut found = Vec::new();
    for (at, block) in items.iter().enumerate() {
        let Node::Block { stmts, .. } = block else {
            continue;
        };
        let kept = stmts
            .iter()
            .filter_map(|item| private(item, &module.spelling));
        let mut kept: BTreeSet<&str> = kept.collect();
        let others = items.iter().enumerate().filter(|(other, _)| *other != at);
        for (_, item) in others {
            if kept.is_empty() {
                break;
            }
            let own = own_names(std::slice::from_ref(item));
            walk(item, &mut |node| {
                used(node, &mut |(_, name, span)| {
                    if !own.contains(name) && kept.remove(name) {
                        found.push((name, span));
                    }
                });
            });
        }
    }
    found
}

/// Warn of each item without `pub` of another file or of a block that `module` uses.
pub(super) fn check(
    module: &Module,
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Diagnostic>,
) {
    let here = crate::qualified_enums::current_module_path();
    if here.is_some_and(|path| path.starts_with("std.")) {
        return;
    }
    let mut warn = |text: String, span: Span| {
        let text = format!("{text}: write `pub` before it there; release 0.11 refuses this use");
        errors.push(Diagnostic {
            severity: Severity::Warning,
            ..super::diag_from_span(src, file, text, span, PRIVATE_ITEM_CODE)
        });
    };
    for (name, span) in of_blocks(module) {
        let text = format!("`{name}` has no `pub`, so it is an item of its `module` block only");
        warn(text, span);
    }
    let imports = crate::qualified_enums::module_imports(module);
    let of_program = imports.iter().map(|path| canonical_module(path));
    let imports: Vec<String> = of_program
        .filter(|p| !p.starts_with("crate.std."))
        .collect();
    let of_table = |t: &ModuleTable| t.has_unshown();
    if !table::with(|t| t.is_some_and(of_table))
        && !crate::ir::with_global_enums(|g| g.qualified.has_private())
    {
        return;
    }
    let own = own_names(&module.items);
    let (mut asked, mut seen) = (BTreeSet::new(), BTreeSet::new());
    for item in &module.items {
        walk(item, &mut |node| {
            used(node, &mut |(word, name, span)| {
                let owner = named_owner(span, name).or_else(|| {
                    let own = word.is_none() && own.contains(name);
                    let first = !own && asked.insert((word, name));
                    first.then(|| owner_of(word, name, &imports))?
                });
                let Some(of) = owner.filter(|of| kept(of, name)) else {
                    return;
                };
                if !seen.insert((of.clone(), name)) {
                    return;
                }
                let of = of.trim_start_matches("crate.");
                let text =
                    format!("`{name}` of `{of}` has no `pub`, so it is an item of that file only");
                warn(text, span);
            });
        });
    }
}
