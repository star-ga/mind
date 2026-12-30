// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with a result type that can come to its end without a value is built, with the
//! warning `no_value` at its closing brace, and so is a `return;` in it, at its place. A later
//! release refuses both. The text alone decides: `return`, an endless loop and a call that never
//! comes back end a way, and an `if` without `else`, a `while` and a `for` do not.
//!
//! Where no line of such a function gives a value, a call whose result is read is refused (E2001).
//! A function without a result type may give a value on one way: the read of it is warned.

use std::collections::BTreeSet;

use super::walk::Walk;
use super::{End, Facts, TYPE_ERR_CODE, at, nerve_walk};
use crate::ast::{FnDefData, Module, Node, Span};
use crate::diagnostics::{NO_VALUE_CODE, Severity};
use crate::eval::lower::collection_result::{functions, value_reads};
use crate::type_checker::{Pretty, diag_from_span};

const READ: &str = "type mismatch: no value is read here";
const LATER: &str = "from 0.11 on this is refused";
const GIVES_ZERO: &str = ", and such a call gives 0; end it with `return <value>;` or an \
                          expression (there an `if` needs an `else`)";
const STOPS: &str = ", and a run that comes there stops the program with the status 77; end it \
                     with `return <value>;` or an expression (there an `if` needs an `else`)";
const BEHIND_LAST: &str = ": a `;` stands behind its last expression; take the `;` away or write \
                           `return <value>;`";
const BEHIND_A_WAY: &str = ": a `;` stands behind the last expression of a branch at its end; \
                            take the `;` away or write `return <value>;`";

/// The text for a function that can come to its end without a value.
fn no_end(def: &FnDefData, why: &str) -> String {
    let name = &def.name;
    format!(
        "type mismatch: the function `{name}` can come to its end without a value{why}; {LATER}"
    )
}

/// Does a run that comes to an open end of `def` stop the program (`local_qualifier::stop_ends`)?
#[cfg(feature = "std-surface")]
fn stops(facts: &Facts, module: &Module, def: &FnDefData) -> bool {
    use crate::eval::lower::collection_result::unread_results::{may_be_read, may_drop};
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let read = || {
        let own = defs.iter().find(|(_, other)| std::ptr::eq(*other, def));
        own.is_none_or(|(name, _)| may_be_read(module, name))
    };
    super::empty_ends::has_none(module, facts, def) && (!may_drop(def) || read())
}

#[cfg(not(feature = "std-surface"))]
fn stops(_facts: &Facts, _module: &Module, _def: &FnDefData) -> bool {
    false
}

/// Does a `;` stand behind the last expression of a way through `stmts`? `open` holds the
/// statements that give no value without a `;` too.
fn ends_behind(facts: &Facts, stmts: &[Node], form: Span, open: &BTreeSet<(usize, usize)>) -> bool {
    let Some(last) = stmts.last() else {
        return false;
    };
    match last {
        _ if open.contains(&at(last.span())) => false,
        _ if facts.ends_in_semicolon(last, form) => !ends_a_way(last) && !gives_nothing(last),
        Node::Block { stmts, span } | Node::Region { body: stmts, span } => {
            ends_behind(facts, stmts, *span, open)
        }
        Node::If {
            then_branch,
            else_branch: Some(other),
            span,
            ..
        } => ends_behind(facts, then_branch, *span, open) || ends_behind(facts, other, *span, open),
        Node::Match { arms, .. } => arms.iter().any(|arm| {
            ends_behind(
                facts,
                std::slice::from_ref(&arm.body),
                arm.body.span(),
                open,
            )
        }),
        _ => false,
    }
}

/// Does `last` never hand on to the end of its list?
fn ends_a_way(last: &Node) -> bool {
    matches!(
        last,
        Node::Return { .. } | Node::While { .. } | Node::Break { .. } | Node::Continue { .. }
    )
}

/// The functions whose reads are judged.
#[derive(Default)]
pub(super) struct Judged {
    /// With a result type, and no line gives a value: a read is refused.
    none: BTreeSet<*const FnDefData>,
    /// Without one, with a value on one way and none on another: a read is warned.
    some: BTreeSet<*const FnDefData>,
}

/// Asked before a `;` behind a brace counts: it drops a value and gives none to refuse.
pub(super) fn judged<'a>(facts: &Facts<'a>, module: &'a Module) -> Judged {
    let mut found = Judged::default();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::FnDef(def, span) = node else {
                return;
            };
            if facts.lifted.contains(&(span.start(), span.end())) || def.name == "main" {
                return;
            }
            let typed = def.ret_type.as_ref().is_some_and(|t| facts.has_value(t));
            let none = typed
                && (shows_no_value(def) || ends_in_nothing(facts, module, def))
                // A function that never comes back has no end.
                && !Walk::never_returns(facts, def);
            if none {
                found.none.insert(&**def as *const FnDefData);
            }
            if Walk::gives_on_some_way(facts, def) {
                found.some.insert(&**def as *const FnDefData);
            }
        });
    }
    found
}

/// Warn at the closing brace of each function with a result type whose end can give no value, and at
/// each `return;` in it.
pub(super) fn open_ends<'a>(
    facts: &mut Facts<'a>,
    module: &'a Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut found = Vec::new();
    let mut open = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::FnDef(def, span) = node else {
                return;
            };
            if facts.lifted.contains(&(span.start(), span.end())) {
                return;
            }
            if !def.ret_type.as_ref().is_some_and(|t| facts.has_value(t)) {
                return;
            }
            let brace = Span::new(span.end().saturating_sub(1), span.end());
            let end = Walk::end_of(facts, def);
            let dropped = end != End::Never && drops_its_end(def, brace, src);
            if dropped {
                found.push((brace, no_end(def, BEHIND_LAST)));
            } else if end == End::Unit {
                open.push((brace, &**def));
            }
            for at in bare_returns(&def.body) {
                let then = if stops(facts, module, def) {
                    "a run that comes here stops the program with the status 77"
                } else {
                    "such a call gives 0"
                };
                let text = format!(
                    "return type mismatch: this `return` gives no value, and the function `{}` has \
                     a result type, so {then}; write `return <value>;`; {LATER}",
                    def.name
                );
                found.push((at, text));
            }
        });
    }
    // A way whose last expression has a `;` still gives its value: only the others give 0.
    let braces = std::mem::take(&mut facts.braces);
    let ways: Vec<_> = (open.iter())
        .map(|(_, def)| Walk::ways(facts, def))
        .collect();
    facts.braces = braces;
    for ((brace, def), (end, open)) in open.into_iter().zip(ways) {
        let open = open.into_iter().map(at).collect();
        let behind = ends_behind(facts, &def.body, Span::new(0, 0), &open);
        if end == End::Unit || !behind {
            let then = if stops(facts, module, def) {
                STOPS
            } else {
                GIVES_ZERO
            };
            found.push((brace, no_end(def, then)));
        }
        if behind {
            found.push((brace, no_end(def, BEHIND_A_WAY)));
        }
    }
    found.sort_by_key(|(at, _)| (at.start(), at.end()));
    for (at, text) in found {
        warn(src, file, text, at, errs);
    }
}

/// Warn at each operator behind the brace of a form that begins a statement: this release builds it.
pub(super) fn brace_ends(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    for (at, text) in crate::parser::lost::brace_end::later(&module.items, src) {
        warn(src, file, text, at, errs);
    }
}

fn warn(src: &str, file: Option<&str>, text: String, at: Span, errs: &mut Vec<Pretty>) {
    let mut warning = diag_from_span(src, file, text, at, NO_VALUE_CODE);
    warning.severity = Severity::Warning;
    errs.push(warning);
}

/// Does `;` stand behind the last expression of `def`, so that its value is dropped?
fn drops_its_end(def: &FnDefData, brace: Span, src: &str) -> bool {
    let Some(last) = def.body.last() else {
        return false;
    };
    let behind = src.get(last.span().end()..brace.start());
    let behind = behind.map(|text| crate::parser::blank_comments(text).trim_start().to_string());
    !ends_a_way(last) && !gives_nothing(last) && behind.is_some_and(|text| text.starts_with(';'))
}

/// The places of `return;` in `stmts`. A function and a closure in them have a result of their own.
fn bare_returns(stmts: &[Node]) -> Vec<Span> {
    let mut found = Vec::new();
    let mut work: Vec<&Node> = stmts.iter().collect();
    while let Some(node) = work.pop() {
        match node {
            Node::Return { value: None, span } => found.push(*span),
            Node::FnDef(..) | Node::Closure(..) => {}
            _ => nerve_walk::for_each_child(node, &mut |child| work.push(child)),
        }
    }
    found
}

/// Is `last` a statement with no value: a binding, a store, a loop, or a block or an `if` whose
/// branches end in one?
fn gives_nothing(last: &Node) -> bool {
    let ends = |stmts: &[Node]| stmts.last().is_none_or(gives_nothing);
    match last {
        Node::Let { .. } | Node::LetTuple { .. } | Node::Print { .. } => true,
        Node::Assign { .. } | Node::IndexAssign { .. } | Node::FieldAssign { .. } => true,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } => true,
        Node::Block { stmts, .. } => ends(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => ends(then_branch) && else_branch.as_ref().is_none_or(|branch| ends(branch)),
        _ => false,
    }
}

/// Is the last statement one without a value, and no `return` of the body gives one?
fn shows_no_value(def: &FnDefData) -> bool {
    let returns = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
    def.body.last().is_none_or(|last| {
        gives_nothing(last) && !def.body.iter().any(|n| nerve_walk::any(n, &returns))
    })
}

/// Does the body end in a region, or in a call of a function of the file, that gives no value?
/// A function of another file may never come back, so a call of one is judged only where its file
/// says that it does.
fn ends_in_nothing<'a>(facts: &Facts<'a>, module: &Module, def: &'a FnDefData) -> bool {
    let judged = match def.body.last() {
        Some(Node::Region { .. }) => true,
        Some(Node::Call { callee, span, .. }) => {
            if super::undeclared::ends_far(module, callee, *span) {
                let returns = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
                return !def.body.iter().any(|n| nerve_walk::any(n, &returns));
            }
            facts.fns.contains_key(&("", &**callee))
        }
        _ => false,
    };
    judged && Walk::gives_none(facts, None, &def.params, &def.body)
}

/// Refuse each read of a function of `none`; warn at one of `some`, which has a value on one of
/// its ways, and where only some way of a function calls one of `none`.
pub(super) fn reads(
    module: &Module,
    Judged { none, some }: &Judged,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if none.is_empty() && some.is_empty() {
        return;
    }
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let names = |of: &BTreeSet<*const FnDefData>| -> BTreeSet<String> {
        let found = defs
            .iter()
            .filter(|(_, def)| of.contains(&(*def as *const FnDefData)));
        found.map(|(name, _)| name.clone()).collect()
    };
    let (refused, doubted) = value_reads(module, names(none), names(some), &|_, _, _| false);
    for (name, span) in refused {
        let text = format!(
            "{READ}: the function `{name}` comes to its end without one; end it with \
             `return <value>;` or an expression"
        );
        errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
    }
    for (name, span) in doubted {
        let text = format!(
            "`{name}(...)` may give no value here: a way of the function ends without one, and \
             such a call gives 0; end each way with a value"
        );
        warn(src, file, text, span, errs);
    }
}
