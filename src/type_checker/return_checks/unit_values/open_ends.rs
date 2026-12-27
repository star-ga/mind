// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a function with a result type whose text does not give a value at each end.
//!
//! An end without a value gave 0, or read what lay around. The text alone decides, as the language
//! says: `return`, an endless loop and a call that never comes back end a way, and an `if` without
//! `else`, a `while` and a `for` do not. A `return;` in such a function is refused at its place.
//!
//! A function without a result type is no such function: where only some way of it gives a value,
//! the place that reads the call is warned.

use std::collections::BTreeSet;

use super::walk::Walk;
use super::{End, Facts, TYPE_ERR_CODE, nerve_walk};
use crate::ast::{FnDefData, Module, Node, Span};
use crate::diagnostics::{NO_VALUE_CODE, Severity};
use crate::eval::lower::collection_result::{functions, value_reads};
use crate::type_checker::{Pretty, diag_from_span};

/// The functions without a result type that give a value on one of their ways.
pub(super) fn on_one_way<'a>(facts: &Facts<'a>, module: &'a Module) -> BTreeSet<*const FnDefData> {
    let mut some = BTreeSet::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::FnDef(def, span) = node else {
                return;
            };
            let lifted = facts.lifted.contains(&(span.start(), span.end()));
            if !lifted && def.name != "main" && Walk::gives_on_some_way(facts, def) {
                some.insert(&**def as *const FnDefData);
            }
        });
    }
    some
}

pub(super) fn open_ends<'a>(
    facts: &Facts<'a>,
    module: &'a Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut found = Vec::new();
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
            let open = match Walk::end_of(facts, def) {
                End::Never => false,
                End::Unit => true,
                End::Value => drops_its_end(def, brace, src),
            };
            if open {
                let text = format!(
                    "type mismatch: the function `{}` can come to its end without a value; end it \
                     with `return <value>;` or with an expression that has no `;` behind it (an \
                     `if` there needs an `else`)",
                    def.name
                );
                found.push((brace, text));
            }
            for at in bare_returns(&def.body) {
                let text = format!(
                    "return type mismatch: this `return` gives no value, and the function `{}` has a \
                     result type; write `return <value>;`",
                    def.name
                );
                found.push((at, text));
            }
        });
    }
    found.sort_unstable_by_key(|(at, _)| (at.start(), at.end()));
    for (at, text) in found {
        errs.push(diag_from_span(src, file, text, at, TYPE_ERR_CODE));
    }
}

/// Does `;` stand behind the last expression of `def`, so that its value is dropped?
fn drops_its_end(def: &FnDefData, brace: Span, src: &str) -> bool {
    let Some(last) = def.body.last() else {
        return false;
    };
    let ends_a_way = matches!(
        last,
        Node::Return { .. } | Node::While { .. } | Node::Break { .. } | Node::Continue { .. }
    );
    let behind = src.get(last.span().end()..brace.start());
    let behind = behind.map(|text| crate::parser::blank_comments(text).trim_start().to_string());
    !ends_a_way && behind.is_some_and(|text| text.starts_with(';'))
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

/// Warn at each read of a function of `some`, which has a value on one of its ways.
pub(super) fn reads(
    module: &Module,
    some: &BTreeSet<*const FnDefData>,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if some.is_empty() {
        return;
    }
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let found = defs
        .iter()
        .filter(|(_, def)| some.contains(&(*def as *const FnDefData)));
    let names: BTreeSet<String> = found.map(|(name, _)| name.clone()).collect();
    let (_, doubted) = value_reads(module, BTreeSet::new(), names, &|_, _, _| false);
    for (name, span) in doubted {
        let text = format!(
            "`{name}(...)` may give no value here: a way of the function ends without one, and \
             such a call gives 0; end each way with a value"
        );
        let mut warning = diag_from_span(src, file, text, span, NO_VALUE_CODE);
        warning.severity = Severity::Warning;
        errs.push(warning);
    }
}
