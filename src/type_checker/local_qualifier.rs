// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A path `name.member` where `name` is a local binding and an import.
//!
//! The local wins where its value has `member` and the module is known and declares nothing of
//! that name: [`unfold`] gives the tree that the local reads. `E2730` refuses the binding where
//! the module has the member or its members are not known, and where the local does not take the
//! path. A binding that takes the name of an import and is not read like that keeps its meaning.
//!
//! `import a.b` holds the word `b` and not `a`: the path `a.b.f` with a local `a` that takes `b`
//! is the local's, whatever the module declares. A `std` path stays under the rule above.

use super::diag_from_span;
use crate::ast::{Literal, Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::eval::closures::parts_mut;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "std-surface")]
pub(crate) use super::return_checks::unit_values::closed_ends::{
    close as close_open_ends, giving as functions_that_give,
};
#[cfg(feature = "std-surface")]
use super::return_checks::unit_values::empty_ends;

const BINDING_HIDES_IMPORT: &str = "E2730";

/// The start and the end of a path in the source.
type At = (usize, usize);

/// Each path that a local takes: the words that it has for a qualifier, and its member.
type Heads = BTreeMap<At, (String, String)>;

/// The module that the evaluator runs: [`unfold`], then a 0, an empty value or a stop at each end
/// that has no value.
pub(crate) fn for_eval(module: &Module) -> Option<Module> {
    let read = unfold(module);
    #[cfg(feature = "std-surface")]
    let read = ends(read.as_ref().unwrap_or(module), false).or(read);
    read
}

/// `module`, a file that others import, with a value or a stop at each end of a function that gives
/// none, for the evaluator.
#[cfg(feature = "std-surface")]
pub(crate) fn with_ends(module: &Module) -> Option<Module> {
    ends(module, true)
}

#[cfg(feature = "std-surface")]
fn ends(module: &Module, shared: bool) -> Option<Module> {
    let written = stop_ends::close(module, shared).module;
    close_open_ends(written.as_ref().unwrap_or(module), false).or(written)
}

/// The same for the lowering, or why it is refused: an end without a value and without a stop.
#[cfg(feature = "std-surface")]
pub(crate) fn for_lowering(module: &Module) -> Result<Option<Module>, (&'static str, Span)> {
    let ends = stop_ends::close(module, false);
    if let Some(span) = ends.refused {
        return Err((empty_ends::NO_EMPTY_VALUE, span));
    }
    Ok(close_open_ends(ends.module.as_ref().unwrap_or(module), true).or(ends.module))
}

/// Runs where the qualifiers of the file are installed. One report for each binding.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    #[cfg(feature = "cross-module-imports")]
    for (at, word) in &module.spelling.call_qualifiers {
        use crate::project::active_module_table::{taken_word, two_modules};
        let message = if two_modules(*at) {
            format!("`{word}` names two modules, write the whole path")
        } else if taken_word(*at) {
            format!("`{word}` is a name of this file, write the name that `as` gave the import")
        } else {
            continue;
        };
        let code = crate::type_checker::resolve::UNKNOWN_IDENT_CODE;
        errs.push(diag_from_span(src, file, message, *at, code));
    }
    let mut seen = BTreeSet::new();
    for (binding, path, member, has_member) in &module.spelling.local_heads {
        let refused = *has_member || module_lacks(*path, member);
        if !refused || !seen.insert(binding.start()) {
            continue;
        }
        let name = &src[binding.start()..binding.end()];
        let import = import_of(&module.items, name).unwrap_or_else(|| name.to_string());
        errs.push(diag_from_span(
            src,
            file,
            format!(
                "the binding `{name}` hides the import `{import}`: a path `{name}.` in its scope, \
                 as for `{member}`, reads the module and not the binding; give the binding \
                 another name"
            ),
            *binding,
            BINDING_HIDES_IMPORT,
        ));
    }
}

/// The import that `name` is a qualifier of, as the source writes it.
fn import_of(items: &[Node], name: &str) -> Option<String> {
    items.iter().find_map(|item| match item {
        Node::Import { path, alias, .. } => {
            let ends = [path.first(), path.last(), alias.as_ref()];
            let named = ends.into_iter().flatten().any(|part| part == name);
            let renamed = alias.as_ref().map(|alias| format!(" as {alias}"));
            named.then(|| path.join(".") + &renamed.unwrap_or_default())
        }
        Node::Block { stmts, .. } => import_of(stmts, name),
        _ => None,
    })
}

/// Is the qualifier at `path` one module that is known and has no `member`?
#[cfg(feature = "cross-module-imports")]
fn module_lacks(path: Span, member: &str) -> bool {
    use crate::project::active_module_table::{exports, qualified_owner};
    matches!(qualified_owner(path), Some(Some(owner)) if exports(&owner, member) == Some(false))
}

#[cfg(not(feature = "cross-module-imports"))]
fn module_lacks(_path: Span, _member: &str) -> bool {
    false
}

#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
mod literal_owner;
#[cfg(feature = "std-surface")]
mod stop_ends;
#[cfg(feature = "std-surface")]
pub(crate) use stop_ends::tell as tell_stops;

/// `module` with each path that a local wins read from the local, with the whole name in a call of
/// a number function that is written with its std module, and with the module written on each record
/// literal that its fields decide. `None` without all three.
pub(crate) fn unfold(module: &Module) -> Option<Module> {
    let read = apply(module, &local_reads(module));
    #[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
    let read = literal_owner::write(read.as_ref().unwrap_or(module)).or(read);
    read
}

/// The paths that a local wins. The answer needs the module table of the compile.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn local_reads(module: &Module) -> BTreeSet<At> {
    use crate::project::active_module_table::{qualified_owner, two_modules};
    let mut reads = BTreeSet::new();
    let rows = &module.spelling.local_heads;
    if rows.is_empty() {
        return reads;
    }
    let _file = crate::type_checker::cross_module_types::seen::file_scope(module);
    for (_, path, member, has_member) in rows {
        let free = || {
            !two_modules(*path)
                && matches!(qualified_owner(*path), Some(Some(o)) if declares_none(&o, member))
        };
        // No import holds the first word of a dotted qualifier.
        let dotted = written(module, *path)
            .is_some_and(|word| word.contains('.') && !word.starts_with("std."));
        if *has_member && (dotted || free()) {
            reads.insert((path.start(), path.end()));
        }
    }
    reads
}

#[cfg(not(feature = "cross-module-imports"))]
pub(crate) fn local_reads(_module: &Module) -> BTreeSet<At> {
    BTreeSet::new()
}

/// Is `owner` known, with no declaration `member`, public or private, and none that it gives on?
/// The members of a `std` module are not all written in a source, so they are never known.
#[cfg(feature = "cross-module-imports")]
fn declares_none(owner: &str, member: &str) -> bool {
    use crate::project::active_module_table::with;
    use crate::project::module_table::members::of_import;
    let has = |names: &[String]| names.iter().any(|name| name == member);
    let own = with(|table| -> Option<bool> {
        let module = table?.get(owner)?;
        Some(has(&module.declared) || has(&module.exported) || has(&module.withheld))
    });
    !owner.starts_with("std.")
        && own == Some(false)
        && !of_import(owner).iter().any(|(name, _)| name == member)
}

/// `module` with the paths of `reads` as the parser reads them for a name that is no import.
/// A path that this pass cannot write stays, so the check refuses its binding.
pub(crate) fn apply(module: &Module, reads: &BTreeSet<At>) -> Option<Module> {
    let read = read_locals(module, reads);
    #[cfg(feature = "cross-module-imports")]
    return crate::number_fns::of_std::named(read.as_ref().unwrap_or(module)).or(read);
    #[cfg(not(feature = "cross-module-imports"))]
    read
}

fn read_locals(module: &Module, reads: &BTreeSet<At>) -> Option<Module> {
    let mut heads = Heads::new();
    for (_, path, member, _) in &module.spelling.local_heads {
        let at = (path.start(), path.end());
        if let Some(word) = written(module, *path).filter(|_| reads.contains(&at)) {
            heads.insert(at, (word.clone(), member.clone()));
        }
    }
    if heads.is_empty() {
        return None;
    }
    let mut out = module.clone();
    let mut done = BTreeSet::new();
    for item in &mut out.items {
        read_local(item, &heads, &mut done);
    }
    let open = |span: &Span| !done.contains(&(span.start(), span.end()));
    out.spelling.call_qualifiers.retain(|(span, _)| open(span));
    out.spelling.local_heads.retain(|(_, span, ..)| open(span));
    Some(out)
}

/// The qualifier that the parser dropped from the path at `at`.
fn written(module: &Module, at: Span) -> Option<&String> {
    let mut all = module.spelling.call_qualifiers.iter();
    all.find(|(span, _)| *span == at).map(|(_, word)| word)
}

/// The value that the words of `path` reach from the offset `from`, as the parser reads them.
fn receiver(from: usize, path: &str) -> Box<Node> {
    let mut words = path.split('.');
    let head = words.next().unwrap_or(path);
    let mut end = from + head.len();
    let mut value = Node::Lit(Literal::Ident(head.to_string()), Span::new(from, end));
    for word in words {
        end += 1 + word.len();
        value = Node::FieldAccess {
            receiver: Box::new(value),
            field: word.to_string(),
            span: Span::new(from, end),
        };
    }
    Box::new(value)
}

fn read_local(node: &mut Node, heads: &Heads, done: &mut BTreeSet<At>) {
    for part in parts_mut(node) {
        read_local(part, heads, done);
    }
    if let Some((at, read)) = local_form(node, heads) {
        done.insert(at);
        *node = read;
    }
}

/// What the parser gives for `node` when the head of its path is no import.
fn local_form(node: &mut Node, heads: &Heads) -> Option<(At, Node)> {
    match node {
        Node::Lit(Literal::Ident(name), span) => {
            let at = (span.start(), span.end());
            let (head, _) = heads.get(&at)?;
            let read = Node::FieldAccess {
                receiver: receiver(span.start(), head),
                field: std::mem::take(name),
                span: *span,
            };
            Some((at, read))
        }
        Node::Call { callee, args, span } => {
            // `x.sum()` and `x.mean()` are tensor reductions for a name that is no import.
            if args.is_empty() && (callee == "sum" || callee == "mean") {
                return None;
            }
            let at = (span.start(), span.end());
            let (head, _) = heads.get(&at)?;
            let call = Node::MethodCall {
                receiver: receiver(span.start(), head),
                method: std::mem::take(callee),
                args: std::mem::take(args),
                span: *span,
            };
            Some((at, call))
        }
        // A store starts with its path. One that is the body of a match arm starts at the
        // pattern, so it stays.
        Node::Assign { name, value, span } => {
            let from = (span.start(), 0)..(span.start() + 1, 0);
            let (at, (head, _)) = heads.range(from).find(|(_, (_, m))| m == name)?;
            let store = Node::FieldAssign {
                receiver: receiver(span.start(), head),
                field: std::mem::take(name),
                value: std::mem::replace(value, receiver(span.start(), head)),
                span: *span,
            };
            Some((*at, store))
        }
        _ => None,
    }
}
