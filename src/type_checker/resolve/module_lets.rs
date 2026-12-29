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

use std::cell::{Cell, RefCell};

use super::{FxSet, UNDECLARED_ASSIGN_CODE, UNKNOWN_IDENT_CODE};
use crate::ast::{Module, Node};
use crate::diagnostics::{Diagnostic, Severity};

const WHY: &str = "a function does not see a `let` outside of it";

thread_local! {
    /// The names of the module lets around the function that is checked.
    static LETS: RefCell<FxSet> = RefCell::new(FxSet::default());
    static STATE: Cell<State> = const { Cell::new(State::Collected) };
}

/// Are the lets and the names of the file collected? `Asked`: they are not, and a check wanted to
/// know them.
#[derive(Clone, Copy, PartialEq)]
enum State {
    Collected,
    Missing,
    Asked,
}

/// Run the check of a file. In one without a function or a closure (`inner`), only a report asks
/// for the lets and for `file_names`: the check runs without them first, and again when one asked.
pub(crate) fn with_names<T>(inner: bool, check: impl Fn() -> T) -> T {
    let run = |state| {
        let outer = STATE.replace(state);
        let found = check();
        (found, STATE.replace(outer) == State::Asked)
    };
    if !inner {
        let (found, asked) = run(State::Missing);
        if !asked {
            return found;
        }
    }
    run(State::Collected).0
}

/// Are the names collected in this run of the check?
pub(super) fn collected() -> bool {
    STATE.get() == State::Collected
}

/// Is the file under check known to have no function? One that has none is checked a second time,
/// with its names, when a report asks for them: that run looks at everything.
pub(crate) fn without_functions() -> bool {
    !collected()
}

pub(super) fn ask() {
    if STATE.get() == State::Missing {
        STATE.set(State::Asked);
    }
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
    if collected() {
        collect(&module.items, &mut now);
    }
    LETS.with(|lets| lets.replace(now));
    Scope(outer)
}

/// A file starts with no let around it.
pub(crate) fn enter_file() -> Scope {
    Scope(LETS.with(RefCell::take))
}

/// The lets that the function under check does not see.
pub(super) fn current() -> FxSet {
    ask();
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
    ask();
    let unresolved = matches!(report.code, UNKNOWN_IDENT_CODE | UNDECLARED_ASSIGN_CODE);
    if unresolved && LETS.with(|lets| lets.borrow().contains(name)) {
        report.code = UNKNOWN_IDENT_CODE;
        let message = report.message.split(" — ").next().unwrap_or_default();
        let hint = format!("write `const {name}`, or give it as a parameter");
        report.message = format!("{message}: {WHY}; {hint}");
    }
    report
}

/// `mindc test` still runs a function that reads or assigns a module `let`: it says so, once for
/// each such name of the file. `mindc check` and the builds refuse it, and a later release will
/// refuse it here too.
pub(crate) fn warn(path: &std::path::Path, source: &str) {
    let Ok(module) = crate::parser::parse(source) else {
        return;
    };
    let mut lets = FxSet::default();
    collect(&module.items, &mut lets);
    if lets.is_empty() {
        return;
    }
    let reports = crate::type_checker::check_module_types(&module, source, &Default::default());
    for mut report in reports.into_iter().filter(|d| d.message.contains(WHY)) {
        report.severity = Severity::Warning;
        report
            .message
            .push_str("; `mindc test` still reads it, and a later release refuses it");
        let shown = crate::diagnostics::render(source, &report);
        eprintln!("warning[test]: in {}:\n{shown}", path.display());
    }
}

/// Does this report of the whole type check fail `mindc test` for its entry file: an unknown
/// call, or a form that `check_forms` refuses, which only that check judges with the imports in
/// view? A warning refuses nothing.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn of_entry(diag: &crate::diagnostics::Diagnostic) -> bool {
    #[cfg(feature = "std-surface")]
    let form = super::super::return_checks::is_form(&diag.message)
        && crate::diagnostics::severity_of(diag.code) == Severity::Error;
    #[cfg(not(feature = "std-surface"))]
    let form = false;
    diag.code == "E2003" || form || super::name_rules::is_refusal(diag)
}

/// The refusal of `check_forms` for `mindc test`, which runs the
/// source without the whole type check. In a project that check ran already (`of_entry`), and
/// the source alone does not tell what an import declares.
#[cfg(feature = "std-surface")]
pub(crate) fn refuse(module: &Module, source: &str) -> Result<(), String> {
    if crate::qualified_enums::current_module_path().is_some() {
        return Ok(());
    }
    let mut found = Vec::new();
    super::super::return_checks::check_forms(module, source, None, &mut found);
    // A warning is printed and refuses nothing.
    let found = crate::diagnostics::report_sign_changes(found, source);
    match found.first() {
        Some(report) => Err(crate::diagnostics::render(source, report)),
        None => Ok(()),
    }
}
