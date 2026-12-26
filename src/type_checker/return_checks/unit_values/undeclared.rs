// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function that declares no result gives its caller no value. `fn raw(x: u64) { x }` is built,
//! but no type of its last value reaches the call, which read it as an `i64`: a large `u64` was
//! below 0 and a `u8` had 64 bits. A call whose value is read is refused (E2001); a call that is
//! a statement stays.

use std::collections::BTreeSet;

use super::walk::Walk;
use super::{Facts, TYPE_ERR_CODE, nerve_walk};
use crate::ast::{FnDefData, Module, Node, Span};
use crate::eval::lower::collection_result::{functions, plain_reads};
use crate::type_checker::{Pretty, diag_from_span};

const READ: &str = "type mismatch: this call gives no value";

/// Does `def` declare no result and give a value on one of its ways?
fn is_undeclared(facts: &Facts<'_>, def: &FnDefData) -> bool {
    def.ret_type.is_none() && !def.is_test && Walk::gives_value(facts, def)
}

/// The functions of the file that do, under the names of their calls.
fn names(facts: &Facts<'_>, items: &[Node]) -> BTreeSet<String> {
    let mut defs = Vec::new();
    functions(items, &mut defs);
    // The end of a closure has no `;` rule of its own: the lowering writes its `return`.
    let lifted = |def: &FnDefData| def.name.starts_with("__cl");
    let found = defs.into_iter();
    found
        .filter(|(_, def)| !lifted(def) && is_undeclared(facts, def))
        .map(|(name, _)| name)
        .collect()
}

/// Refuse each read of a function that declares no result and gives a value.
pub(super) fn check(
    facts: &Facts<'_>,
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    for (name, span) in plain_reads(module, names(facts, &module.items), &far) {
        let text = format!(
            "{READ}: the function `{name}` declares no result; write the type of its result, \
             `fn {name}(..) -> i64`, or drop the value that ends it"
        );
        errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
    }
}

/// Is `name`, written with the module `of`, such a function of another file?
#[cfg(feature = "cross-module-imports")]
fn far(name: &str, of: Option<&str>, _: bool) -> bool {
    crate::project::active_module_table::function_says(name, of, super::UNDECLARED)
}

#[cfg(not(feature = "cross-module-imports"))]
fn far(_: &str, _: Option<&str>, _: bool) -> bool {
    false
}

/// What the importers have to know of the functions of `items`: `(f, "=")` for one that declares no
/// result and gives a value, `(f, ".")` for one that gives none and surely comes back.
#[cfg(feature = "cross-module-imports")]
pub(super) fn marks(facts: &Facts<'_>, items: &[Node]) -> Vec<(String, String)> {
    let undeclared = names(facts, items).into_iter();
    let mut marks: Vec<_> = undeclared
        .map(|name| (name, super::UNDECLARED.to_string()))
        .collect();
    for ((owner, name), defs) in &facts.fns {
        let unit = facts.unit.contains(&(*owner, *name));
        if owner.is_empty() && unit && defs.iter().all(|def| comes_back(def)) {
            marks.push((name.to_string(), super::COMES_BACK.to_string()));
        }
    }
    marks
}

/// Does each run of `def` come back to its caller? One that calls or loops may not.
#[cfg(feature = "cross-module-imports")]
fn comes_back(def: &FnDefData) -> bool {
    let leaves = |node: &Node| {
        matches!(
            node,
            Node::Call { .. } | Node::MethodCall { .. } | Node::While { .. } | Node::Assert { .. }
        )
    };
    !def.body.iter().any(|stmt| nerve_walk::any(stmt, &leaves))
}

/// Is `name`, called at `span`, a function of another file that gives no value and comes back?
#[cfg(feature = "cross-module-imports")]
pub(super) fn ends_far(module: &Module, name: &str, span: Span) -> bool {
    let mut written = module.spelling.call_qualifiers.iter();
    let written = written.find(|(at, _)| *at == span);
    let of = written.map(|(_, of)| of.as_str());
    crate::project::active_module_table::function_says(name, of, super::COMES_BACK)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn ends_far(_: &Module, _: &str, _: Span) -> bool {
    false
}
