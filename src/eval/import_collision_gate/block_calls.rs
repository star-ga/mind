// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A call of an imported function where a function in a `module` block of this file has its name.
//!
//! The parser folds `a.f` to `f`, and the functions of a block are emitted with the ones of the
//! file: the call reaches the function of the block. Where the two are not one function, a call
//! that runs is refused; where nothing reaches the call, or the gate can not see whether they are
//! one, it is a warning. A bare `f()` and `block.f()` mean the function of the file and stay, also
//! beside an import of `f` itself.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Node, Span};
use crate::diagnostics::{ColorChoice, DiagnosticEmitter, DiagnosticFormat, Severity};
use crate::project::active_module_table as table;
use crate::type_checker::nerve_walk;

#[path = "block_reach.rs"]
pub(super) mod block_reach;

use super::const_calls::block_meaning::Others;
use super::const_calls::block_meaning::block_compare::Verdict;

/// The functions that stand in a `module` block, with the place of each.
fn block_fns<'a>(items: &'a [Node], inside: bool, out: &mut BTreeMap<&'a str, Span>) {
    for item in items {
        match item {
            Node::FnDef(fd, span) if inside => {
                out.insert(&fd.name, *span);
            }
            Node::Block { stmts, .. } => block_fns(stmts, true, out),
            _ => {}
        }
    }
}

/// One refusal for each function of a block that a call of an imported module would reach.
pub(super) fn check(
    module: &crate::ast::Module,
    src: &str,
    file: Option<&str>,
) -> Vec<crate::diagnostics::Diagnostic> {
    let mut own = BTreeMap::new();
    block_fns(&module.items, false, &mut own);
    if own.is_empty() {
        return Vec::new();
    }
    let _scope = crate::type_checker::cross_module_types::seen::file_scope(module);
    let words: BTreeMap<(usize, usize), String> = module
        .spelling
        .call_qualifiers
        .iter()
        .map(|(at, word)| ((at.start(), at.end()), word.replace("::", ".")))
        .collect();
    let mut calls = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::Call { callee, span, .. } = node else {
                return;
            };
            let word = words.get(&(span.start(), span.end()));
            if let (Some((&name, &at)), Some(word)) = (own.get_key_value(callee.as_str()), word) {
                calls.push((name, at, *span, word.as_str()));
            }
        });
    }
    // The other modules are read only where there is a call to judge.
    if calls.is_empty() {
        return Vec::new();
    }
    let here = crate::qualified_enums::current_module_path();
    let project = crate::ir::with_global_enums(|g| g.string_project.clone());
    let others = project.as_ref().map(|project| {
        let here = here.clone().unwrap_or_default();
        Others::new(&project.modules, here, module)
    });
    let mut reached: Option<BTreeSet<(usize, usize)>> = None;
    let (mut refused, mut unreached) = (BTreeMap::new(), BTreeMap::new());
    for (name, at, call, word) in calls {
        let key = (call.start(), call.end());
        let owners = match table::lookup_qualified_fn(call, name) {
            // A module that only gives the name on is asked who declares it.
            table::QualifiedFn::Found(owner, _)
                if others.as_ref().is_none_or(|o| o.declares(&owner, name)) =>
            {
                BTreeSet::from([owner])
            }
            _ => others
                .as_ref()
                .map_or_else(BTreeSet::new, |others| others.behind(word, name)),
        };
        let verdict = owners
            .iter()
            // A std function of the name has a link name of its own (`link_names`).
            .filter(|owner| !owner.starts_with("std.") && here.as_deref() != Some(owner.as_str()))
            .map(|owner| {
                let compare = |others: &Others| others.one_function(name, owner);
                others.as_ref().map_or(Verdict::Different, compare)
            })
            .max()
            .unwrap_or(Verdict::Same);
        if verdict == Verdict::Same {
            continue;
        }
        // Another function, and the call runs: else a warning.
        let runs = verdict == Verdict::Different && {
            let reached = reached.get_or_insert_with(|| {
                let outside = others.as_ref().map(Others::outside_calls);
                block_reach::reached(module, &outside.unwrap_or_default())
            });
            reached.contains(&key)
        };
        if runs {
            refused.insert(name, at);
        } else {
            unreached.insert(name, call);
        }
    }
    let warnings: Vec<_> = unreached
        .into_iter()
        .filter(|(name, _)| !refused.contains_key(name))
        .map(|(name, call)| {
            let mut warning = super::refusal(name, call, src, file);
            warning.severity = Severity::Warning;
            warning.message = format!(
                "this call of the imported `{name}` reaches the function `{name}` of a `module` \
                 block of this file, and the two may not be one function; rename one"
            );
            warning
        })
        .collect();
    if !warnings.is_empty() {
        DiagnosticEmitter::new(DiagnosticFormat::Human, ColorChoice::Auto)
            .emit_all(&warnings, Some(src));
    }
    refused
        .into_iter()
        .map(|(name, at)| super::refusal(name, at, src, file))
        .collect()
}
