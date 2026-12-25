// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does a call of another file reach a function whose number no line gives?

use super::{QUALIFIED_CALL_IMPORTS, lookup_visible_fn_owned, qualified, resolve_import, with};

/// Does any function of the project end with a mutator and give a number?
pub(crate) fn any_unread_end() -> bool {
    with(|table| table.is_some_and(|table| table.any_unread_end()))
}

/// Does the call `name(...)` of another file reach one? `written`: the module before the name.
/// `some`: one that has no number on some way only counts.
pub(crate) fn unread_end(name: &str, written: Option<&str>, some: bool) -> bool {
    let current = crate::qualified_enums::current_module_path();
    let module = match written {
        Some(written) => {
            let path: Vec<String> = written
                .replace("::", ".")
                .split('.')
                .map(Into::into)
                .collect();
            // The word may be the name of a `use .. as`: what the file says of the call decides.
            let call = QUALIFIED_CALL_IMPORTS.with(|c| {
                (c.borrow()
                    .iter()
                    .find(|(_, c)| c.0 == written && c.1 == name))
                .map(|c| *c.0)
            });
            let at = call.map(|(from, to)| crate::ast::Span::new(from, to));
            let owner = at.and_then(|at| qualified::qualified_owner(at)?);
            owner.or_else(|| resolve_import(current.as_deref(), &path))
        }
        None => lookup_visible_fn_owned(current.as_deref(), name).and_then(|(module, _)| module),
    };
    module
        .filter(|module| !module.starts_with("std."))
        .is_some_and(|module| {
            with(|table| table.is_some_and(|t| t.ends_unread(&module, name, some)))
        })
}
