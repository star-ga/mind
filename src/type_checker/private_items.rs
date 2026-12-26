// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function, a struct or an enum without `pub` is an item of its own file. A program that uses
//! one of another file gets the value of that item in this release, and the warning
//! `private_item` at the first use of each name. It refuses nothing.
//
// shortcut: a constant and a type alias are not named, for the tree does not keep their `pub`;
// upgrade when it does. Rust today; the MIND replacement is the name pass of the self-hosted
// front end.

use std::collections::BTreeSet;

use super::nerve_walk::walk;
use crate::ast::{Literal, Module, Node, Pattern, Span};
use crate::diagnostics::{Diagnostic, PRIVATE_ITEM_CODE, Severity};
use crate::project::active_module_table::{self as table, QualifiedFn};
use crate::qualified_enums::canonical_module;

/// Is `name` an item without `pub` of the module `of`?
fn kept(of: &str, name: &str) -> bool {
    table::with(|t| t.is_some_and(|t| t.is_unshown(of, name)))
        || crate::ir::with_global_enums(|g| g.qualified.is_private(&format!("{of}.{name}")))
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

/// The word before the name that `node` uses, the name, and the place.
fn used(node: &Node) -> Option<(Option<&str>, &str, Span)> {
    let (path, span) = match node {
        Node::Call {
            callee: path, span, ..
        }
        | Node::StructLit {
            name: path, span, ..
        }
        | Node::Lit(Literal::Ident(path), span) => (path.as_str(), *span),
        _ => return None,
    };
    let head = path.split("::").next().unwrap_or(path);
    Some(match head.rsplit_once('.') {
        Some((word, name)) => (Some(word), name, span),
        None => (None, head, span),
    })
}

/// The module of the program whose item without `pub` the node uses, and the name.
fn private_use<'a>(
    node: &'a Node,
    imports: &[String],
    own: &BTreeSet<&str>,
) -> Option<(String, &'a str, Span)> {
    let (word, name, span) = used(node)?;
    let of = |module: &&String| word.is_none_or(|w| module.rsplit('.').next() == Some(w));
    if let QualifiedFn::Found(owner, _) = table::lookup_qualified_fn(span, name) {
        return kept(&owner, name).then_some((owner, name, span));
    }
    if word.is_none() && own.contains(name) {
        return None;
    }
    let mut has = imports.iter().filter(of).filter(|module| {
        table::exports(module, name) == Some(true)
            || crate::ir::with_global_enums(|g| {
                g.qualified.is_declared(&format!("{module}.{name}"))
            })
    });
    let owner = has.next().filter(|_| has.next().is_none())?;
    kept(owner, name).then(|| (owner.clone(), name, span))
}

/// The first use outside of its `module` block of each function, struct and enum that the block
/// declares without `pub`.
fn of_blocks(items: &[Node]) -> Vec<(&str, Span)> {
    let private = |item: &Node| match item {
        Node::FnDef(f, _) if !f.is_pub => Some(f.name.clone()),
        Node::StructDef { name, is_pub, .. } | Node::EnumDef { name, is_pub, .. } if !is_pub => {
            Some(name.clone())
        }
        _ => None,
    };
    let mut found = Vec::new();
    for (at, block) in items.iter().enumerate() {
        let Node::Block { stmts, .. } = block else {
            continue;
        };
        let mut kept: BTreeSet<String> = stmts.iter().filter_map(private).collect();
        let others = items.iter().enumerate().filter(|(other, _)| *other != at);
        for (_, item) in others {
            if kept.is_empty() {
                break;
            }
            let own = own_names(std::slice::from_ref(item));
            walk(item, &mut |node| {
                if let Some((_, name, span)) = used(node) {
                    if !own.contains(name) && kept.remove(name) {
                        found.push((name, span));
                    }
                }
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
    for (name, span) in of_blocks(&module.items) {
        let text = format!("`{name}` has no `pub`, so it is an item of its `module` block only");
        warn(text, span);
    }
    let imports = crate::qualified_enums::module_imports(module);
    let of_program = imports.iter().map(|path| canonical_module(path));
    let imports: Vec<String> = of_program
        .filter(|p| !p.starts_with("crate.std."))
        .collect();
    let any = |module: &String| {
        table::with(|t| t.is_some_and(|t| t.get(module).is_some_and(|m| !m.unshown.is_empty())))
            || crate::ir::with_global_enums(|g| g.qualified.has_private(module))
    };
    if !imports.iter().any(any) {
        return;
    }
    let own = own_names(&module.items);
    let mut seen = BTreeSet::new();
    for item in &module.items {
        walk(item, &mut |node| {
            let Some((of, name, span)) = private_use(node, &imports, &own) else {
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
    }
}
