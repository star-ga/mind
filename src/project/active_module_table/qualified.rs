// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module that the qualifier of a reference names: the parser folds `lib.f(x)` and `lib.K`
//! to the bare member and records the qualifier by its span.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::{ACTIVE, QUALIFIED_CALL_IMPORTS, resolve_import};
use crate::ast::{Literal, Module, Node};
use crate::parser::import_words::{Meant, Words};
use crate::project::module_table::members::functions_given;

/// The written word of a reference, its member, and what the file says about its words.
pub(super) type Written = (String, String, Rc<Words>);

/// `calls` with the member that stands at each span, and with the words of the file.
pub(super) fn with_members(
    mut calls: BTreeMap<(usize, usize), Written>,
    module: &Module,
) -> BTreeMap<(usize, usize), Written> {
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            let (name, span) = match node {
                Node::Lit(Literal::Ident(name), span) => (name, span),
                Node::Call { callee, span, .. } => (callee, span),
                _ => return,
            };
            if let Some(written) = calls.get_mut(&(span.start(), span.end())) {
                written.1.clone_from(name);
            }
        });
    }
    let words = Rc::new(Words::of(module));
    for written in calls.values_mut() {
        written.2 = Rc::clone(&words);
    }
    calls
}

/// What the import `path` of the file `owner` names: a module, and with `use a.S` its item too.
pub(crate) fn import_paths(owner: Option<&str>, path: &[String]) -> Vec<String> {
    let (item, of) = match path.split_last() {
        Some((item, of)) if !of.is_empty() => (item, of),
        _ => return vec![resolve_import(owner, path).unwrap_or_else(|| path.join("."))],
    };
    match resolve_import(owner, path) {
        Some(module) => {
            let last = module.rsplit('.').next();
            let is_item = last == of.last().map(String::as_str) && last != Some(item);
            let named = format!("{module}.{item}");
            match is_item && module != "crate" {
                true => vec![module, named],
                false => vec![module],
            }
        }
        None => {
            let module = resolve_import(owner, of).unwrap_or_else(|| of.join("."));
            vec![format!("{module}.{item}")]
        }
    }
}

/// The module of an import path as it is written. `import main;` names the root file, for which a
/// build records no target: where no module is `main`, the word means `crate`.
fn module_of(path: &str) -> Option<String> {
    let path: Vec<String> = path.split('.').map(str::to_string).collect();
    let current = crate::qualified_enums::current_module_path();
    resolve_import(current.as_deref(), &path).or_else(|| {
        let root = path == ["main"] && super::with(|t| t.is_some_and(|t| t.get("crate").is_some()));
        root.then(|| "crate".to_string())
    })
}

fn gives(owner: &str, name: &str) -> bool {
    #[cfg(feature = "std-surface")]
    if withheld(owner, name) {
        return true;
    }
    exports(owner, name) == Some(true)
        || crate::project::module_table::members::constant_given(owner, name).is_some()
}

/// Does the module of `path` give out `name`, its own or one that it passes on? And else: does it
/// have or pass on only a function without `pub`?
fn declares(path: &str, name: &str) -> (bool, bool) {
    let Some(owner) = module_of(path) else {
        return (crate::number_fns::of_std::gives(path, name), false);
    };
    let unshown = |module: &str| super::with(|t| t.is_some_and(|t| t.is_unshown(module, name)));
    let own = gives(&owner, name);
    if own && !unshown(&owner) {
        return (true, false);
    }
    let behind = functions_given(path, name);
    let shown = behind.iter().any(|module| !unshown(module));
    (shown, !shown && (own || !behind.is_empty()))
}

/// The module that the word of a reference means (`import_words`).
fn choice((word, member, words): &Written) -> Meant<'_> {
    words.meant_given(word, |path| declares(path, member))
}

fn chosen(written: &Written) -> Option<String> {
    match choice(written) {
        Meant::One(path) => module_of(path),
        Meant::Two | Meant::Taken | Meant::Unknown => None,
    }
}

/// The import path that the word of the reference at `span` means, as the file writes it.
pub(crate) fn written_path(span: crate::ast::Span) -> Option<String> {
    match choice(&written_at(span)?) {
        Meant::One(path) => Some(path.to_string()),
        Meant::Two | Meant::Taken | Meant::Unknown => None,
    }
}

fn written_at(span: crate::ast::Span) -> Option<Written> {
    let key = (span.start(), span.end());
    QUALIFIED_CALL_IMPORTS.with(|cell| cell.borrow().get(&key).cloned())
}

/// Does the word at `span` name two modules, so that the member does not say which is meant?
pub(crate) fn two_modules(span: crate::ast::Span) -> bool {
    written_at(span).is_some_and(|written| {
        let member = &written.1;
        !member.is_empty() && !member.contains("::") && choice(&written) == Meant::Two
    })
}

/// Does only a renamed import declare the member at `span`, while the file takes the word?
pub(crate) fn taken_word(span: crate::ast::Span) -> bool {
    written_at(span).is_some_and(|written| choice(&written) == Meant::Taken)
}

/// The defining module of the reference at `span`. `None` without a qualifier, `Some(None)` when
/// the qualifier does not name one imported module.
pub(crate) fn qualified_owner(span: crate::ast::Span) -> Option<Option<String>> {
    Some(chosen(&written_at(span)?))
}

/// Does the module `owner` export `name`? `None` for a module that the table does not hold.
pub(crate) fn exports(owner: &str, name: &str) -> Option<bool> {
    ACTIVE.with(|active| {
        let table = active.borrow();
        let module = table.as_ref()?.get(owner)?;
        Some(module.exported.iter().any(|known| known == name))
    })
}

/// Is `name` a public name of `owner` that a build took off the export list, because two modules
/// give it two values?
#[cfg(feature = "std-surface")]
pub(crate) fn withheld(owner: &str, name: &str) -> bool {
    ACTIVE.with(|active| {
        let table = active.borrow();
        let module = table.as_ref().and_then(|table| table.get(owner));
        module.is_some_and(|module| module.withheld.iter().any(|known| known == name))
    })
}

/// Is the reference at `span` a constant that is written with its module and that no bare name
/// stands for, because two modules give the name? The qualifier says which is meant.
pub(super) fn written_value(span: crate::ast::Span, name: &str) -> bool {
    let Some(Some(owner)) = qualified_owner(span) else {
        return false;
    };
    // Two values: the export list lost the name.
    #[cfg(feature = "std-surface")]
    if withheld(&owner, name) {
        return true;
    }
    // One value: the list has it, but the bare name has no one module.
    exports(&owner, name) == Some(true)
        && !super::current_symbol_exported(name)
        && crate::ir::project_consts::project_const_value(&super::owned_consts::key(&owner, name))
            .is_some()
}

/// A module-qualified call after the parser folds it to the bare member.
pub(crate) enum QualifiedFn {
    /// This span has no recorded qualifier.
    Bare,
    /// The qualifier does not name one imported module, or that module does
    /// not export `name`.
    Missing,
    /// Defining module and exported signature.
    Found(String, crate::project::module_table::ExportedFn),
}

/// Signature of a desugared `qualifier.name` call. A bare call stays
/// [`QualifiedFn::Bare`] so the caller can use the ordinary name lookup, but where the calls of the
/// file mean two functions of the name: then the place says which.
pub(crate) fn lookup_qualified_fn(span: crate::ast::Span, name: &str) -> QualifiedFn {
    let (owner, other) = match qualified_owner(span) {
        Some(None) => return QualifiedFn::Missing,
        Some(Some(owner)) => (Some(owner), QualifiedFn::Missing),
        None => {
            let meant = crate::project::link_names::differing(name, span);
            (meant.map(|(owner, _)| owner), QualifiedFn::Bare)
        }
    };
    let found = ACTIVE.with(|active| {
        let table = active.borrow();
        let module = table.as_ref()?.get(owner.as_ref()?)?;
        module.exported_fns.iter().find(|f| f.name == name).cloned()
    });
    match (owner, found) {
        (Some(owner), Some(signature)) => QualifiedFn::Found(owner, signature),
        _ => other,
    }
}
