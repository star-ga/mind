// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `let` of the module, read or assigned inside of a function.
//!
//! A `let` outside of a function belongs to the statements of a script. A
//! function does not see it: a function that did read one got a value of its
//! own body in its place, with no message. The name is unresolved there, and
//! the report says what to write.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::cell::RefCell;

use super::{FxSet, UNDECLARED_ASSIGN_CODE, UNKNOWN_IDENT_CODE};
use crate::ast::{Module, Node};
use crate::diagnostics::Diagnostic;

const WHY: &str = "a function does not see a `let` outside of it";

thread_local! {
    /// The names of the module lets around the function that is checked.
    static LETS: RefCell<FxSet> = RefCell::new(FxSet::default());
}

/// The lets of a module while its items are checked; it gives the outer ones back.
pub(crate) struct Scope(FxSet);

impl Drop for Scope {
    fn drop(&mut self) {
        LETS.with(|lets| lets.replace(std::mem::take(&mut self.0)));
    }
}

/// The items of a module or of a `module` block: a declaration of an inner
/// module hides an outer `let` of the same name.
pub(crate) fn enter(module: &Module) -> Scope {
    let outer = LETS.with(|lets| lets.borrow().clone());
    let mut now = outer.clone();
    if !now.is_empty() {
        let mut declared = FxSet::default();
        super::collect_decl_names_into(module, &mut declared);
        now.retain(|name| !declared.contains(name));
    }
    collect(&module.items, &mut now);
    LETS.with(|lets| lets.replace(now));
    Scope(outer)
}

/// A file starts with no let around it.
pub(crate) fn enter_file() -> Scope {
    Scope(LETS.with(RefCell::take))
}

/// The lets that the function under check does not see.
pub(super) fn current() -> FxSet {
    LETS.with(|lets| lets.borrow().clone())
}

/// The names that a `let` outside of a function binds, also in a `module` block.
fn collect(items: &[Node], out: &mut FxSet) {
    for item in items {
        match item {
            Node::Let { name, .. } => out.extend([name.clone()]),
            Node::LetTuple { names, .. } => out.extend(names.iter().cloned()),
            Node::Block { stmts, .. } => collect(stmts, out),
            _ => {}
        }
    }
}

/// Add the way out to the report of an unresolved name that a module `let` binds.
pub(crate) fn help(mut report: Diagnostic, name: &str) -> Diagnostic {
    let unresolved = matches!(report.code, UNKNOWN_IDENT_CODE | UNDECLARED_ASSIGN_CODE);
    if unresolved && LETS.with(|lets| lets.borrow().contains(name)) {
        report.code = UNKNOWN_IDENT_CODE;
        let message = report.message.split(" — ").next().unwrap_or_default();
        let hint = format!("write `const {name}`, or give it as a parameter");
        report.message = format!("{message}: {WHY}; {hint}");
    }
    report
}

/// The refusal of a function that reads or assigns a module `let`, for a route
/// that runs the source without the whole type check.
pub(crate) fn refuse(module: &Module, source: &str) -> Result<(), String> {
    let mut lets = FxSet::default();
    collect(&module.items, &mut lets);
    if lets.is_empty() {
        return Ok(());
    }
    let reports = crate::type_checker::check_module_types(module, source, &Default::default());
    match reports.iter().find(|d| d.message.contains(WHY)) {
        Some(report) => Err(crate::diagnostics::render(source, report)),
        None => Ok(()),
    }
}
