// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module that the qualifier of a reference names: the parser folds `lib.f(x)` and `lib.K`
//! to the bare member and records the qualifier by its span.

use super::{ACTIVE, QUALIFIED_CALL_IMPORTS, resolve_import};

/// The defining module of the reference at `span`. `None` without a qualifier, `Some(None)` when
/// the qualifier does not name one imported module.
pub(crate) fn qualified_owner(span: crate::ast::Span) -> Option<Option<String>> {
    let key = (span.start(), span.end());
    let import = QUALIFIED_CALL_IMPORTS.with(|cell| cell.borrow().get(&key).cloned())?;
    let current = crate::qualified_enums::current_module_path();
    Some(import.and_then(|dotted| {
        let path: Vec<String> = dotted.split('.').map(str::to_string).collect();
        resolve_import(current.as_deref(), &path)
    }))
}

/// Does the module `owner` export `name`? `None` for a module that the table does not hold.
pub(crate) fn exports(owner: &str, name: &str) -> Option<bool> {
    ACTIVE.with(|active| {
        let table = active.borrow();
        let module = table.as_ref()?.get(owner)?;
        Some(module.exported.iter().any(|known| known == name))
    })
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
/// [`QualifiedFn::Bare`] so the caller can use the ordinary name lookup.
pub(crate) fn lookup_qualified_fn(span: crate::ast::Span, name: &str) -> QualifiedFn {
    let Some(owner) = qualified_owner(span) else {
        return QualifiedFn::Bare;
    };
    let Some(owner) = owner else {
        return QualifiedFn::Missing;
    };
    let found = ACTIVE.with(|active| {
        active.borrow().as_ref().and_then(|table| {
            table.get(&owner).and_then(|module| {
                module
                    .exported_fns
                    .iter()
                    .find(|function| function.name == name)
                    .cloned()
            })
        })
    });
    match found {
        Some(signature) => QualifiedFn::Found(owner, signature),
        None => QualifiedFn::Missing,
    }
}
