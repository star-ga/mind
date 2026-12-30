// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call that is written with a std module without a source, of a function that another import of
//! std gives: after `import std.math;` and `import std.detmath;` the call `math.exp(x)` is the `exp`
//! of std.detmath, and `math.pow(x, y)` its `pow`. The word of the module says so, also beside a
//! function of the file with that name, so the call gets the word of the module that gives it.
//!
//! `math.pow` of integers is the `pow` of the compiler beside a function of the file. Written
//! numbers alone are a float power, but where the place of an integer takes the result.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use super::{At, at, is_module, no_source, seen, written_path};
use crate::ast::{Module, Node};
use crate::project::module_table::members::given_by;
use crate::project::stdlib::{declared_std_module, given_on::with_given};
use crate::type_checker::nerve_walk::walk;

const POW: &str = "pow";

/// `module` with the path of the module that gives the function as the word of each such call.
pub(super) fn reworded(module: &Module) -> Option<Module> {
    if module.spelling.call_qualifiers.is_empty() {
        return None;
    }
    let mut paths = Vec::new();
    imports(&module.items, &mut paths);
    if !paths.iter().any(|path| no_source(path)) {
        return None;
    }
    let calls = calls(module, &paths);
    if calls.is_empty() {
        return None;
    }
    let mut out = module.clone();
    for (span, word) in &mut out.spelling.call_qualifiers {
        if let Some(from) = calls.get(&at(span)) {
            word.clone_from(from);
        }
    }
    Some(out)
}

/// The place of each such call in `module`, with the one of its import `paths` that gives the
/// function.
fn calls<'p>(module: &Module, paths: &'p [String]) -> BTreeMap<At, &'p String> {
    let with_source = |path: &&String| declared_std_module(path).is_some();
    let std: Vec<&String> = paths.iter().filter(with_source).collect();
    let mut found = BTreeMap::new();
    if std.is_empty() {
        return found;
    }
    let _file = crate::type_checker::cross_module_types::seen::file_scope(module);
    let mut own = BTreeSet::new();
    super::declared(&module.items, &mut own);
    // A std module without a source has no module path.
    let of_program = |path: &String, name: &str| {
        let given = given_by(path, name);
        let of_std = |module: &String| module.is_empty() || module.starts_with("std.");
        !given.iter().all(of_std)
    };
    let mut powers = false;
    for item in &module.items {
        walk(item, &mut |node| {
            let Node::Call { callee, span, .. } = node else {
                return;
            };
            // The bare name is that function already, or an import of the program gives another one.
            let kept = || seen(callee) == Some(true) || paths.iter().any(|p| of_program(p, callee));
            let of_std = || written_path(*span).is_some_and(|path| is_module(&path));
            let from = std.iter().copied().find(|path| gives(path, callee));
            if let Some(from) = from.filter(|_| of_std() && (own.contains(callee) || !kept())) {
                powers |= callee == POW;
                found.insert(at(span), from);
            }
        });
    }
    if powers {
        for call in crate::type_checker::lowering_refusals::whole_powers(module, POW) {
            found.remove(&call);
        }
    }
    found
}

/// The paths of the imports of `items`, also of those in a `module` block.
fn imports(items: &[Node], out: &mut Vec<String>) {
    for item in items {
        match item {
            Node::Import { path, .. } => out.push(path.join(".")),
            Node::Block { stmts, .. } => imports(stmts, out),
            _ => {}
        }
    }
}

/// Does the std module `path` give a function `name`, its own or one that it gives on?
fn gives(path: &str, name: &str) -> bool {
    let is_it = |item: &Node| matches!(item, Node::FnDef(def, _) if def.is_pub && def.name == name);
    let all = with_given([path.to_string()]);
    let mut modules = all.iter().filter_map(|path| declared_std_module(path));
    modules.any(|module| module.items.iter().any(is_it))
}
