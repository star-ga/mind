// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The second check of a file that the shared table of several files does not judge rightly.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use crate::ast::Node;
use crate::lint::rule::RuleRegistry;
use crate::number_fns;
use crate::project::MindcraftConfig;
use crate::project::one_read;
use crate::project::program_names::{called, given_by_imports};
use crate::project::single_file_scope::ProjectTableGuard;
use crate::project::single_file_scope::dependents::{Dependents, imports_nothing};

use crate::type_checker::nerve_walk::walk;
use crate::type_checker::resolve::compiler_answers;

use super::{CheckDiagnostic, CheckOptions, CheckPhase, check_file, offset_to_line_col};

/// The places of nodes, from the start to the end of each.
type Places = Vec<[(usize, usize); 2]>;

/// The places of the calls in `source` of a built-in name, or of a function of a std module that it
/// imports, from their start to their end, where another one of `files` has a function of that name. Only there can a file with no project get an
/// error that is not its own: the call was read against the parameters of a program beside it. The
/// second list has the records and the `match` in the arguments of these calls: they can be of a type
/// of the file beside it.
fn built_in_calls(path: &Path, source: &str, files: &[(PathBuf, String)]) -> (Places, Places) {
    let parsed = one_read::source(path, source).parsed;
    let Some(module) = parsed.module.as_ref() else {
        return Default::default();
    };
    let has = |(other, text): &(PathBuf, String), name: &str| {
        let mut declared = BTreeSet::new();
        let written = other != path && text.contains(&format!("fn {name}"));
        if let Some(module) = written.then(|| one_read::source(other, text).parsed.module.clone()) {
            let items = module.iter().flat_map(|module| &module.items);
            items.for_each(|item| number_fns::declared(std::slice::from_ref(item), &mut declared));
        }
        declared.contains(name)
    };
    let mut own = BTreeSet::new();
    number_fns::declared(&module.items, &mut own);
    let given = given_by_imports(&parsed.imports);
    let answered = |name: &str| compiler_answers(name) || given.contains(name);
    let bare = called(module).into_iter().filter(|name| answered(name));
    let mut names: BTreeSet<String> = bare.map(str::to_string).collect();
    // `v.free()` calls `vec_free`.
    let of_method = |name: &str, method: &str| {
        let front = name.strip_suffix(method);
        front.is_some_and(|front| front.ends_with('_'))
    };
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::MethodCall { method, .. } = node {
                names.extend(given.iter().filter(|name| of_method(name, method)).cloned());
            }
        });
    }
    names.retain(|name| !own.contains(name) && files.iter().any(|file| has(file, name)));
    let place = |node: &Node| {
        let span = node.span();
        [span.start(), span.end()].map(|at| offset_to_line_col(source, at))
    };
    let (mut calls, mut typed) = (Places::new(), Places::new());
    for item in &module.items {
        walk(item, &mut |node| {
            let (args, means) = match node {
                Node::Call { callee, args, .. } => (args, names.contains(callee)),
                Node::MethodCall { method, args, .. } => {
                    (args, names.iter().any(|name| of_method(name, method)))
                }
                _ => return,
            };
            if means {
                calls.push(place(node));
                let mut of_type = |part: &Node| match part {
                    Node::StructLit { .. } | Node::Match { .. } => typed.push(place(part)),
                    _ => {}
                };
                args.iter().for_each(|arg| walk(arg, &mut of_type));
            }
        });
    }
    (calls, typed)
}

/// `found` has the findings of each of `files` with the `shared` table. A file with a type error
/// gets the findings that a check of it alone has, when that takes an error away or says it better.
/// Alone, a file without an `import` does not see the functions of the files beside it: an error at a
/// new place is the fault of that scope, and the file keeps its answer. With no project the file
/// alone has the say at the calls of [`built_in_calls`] only: elsewhere an error can be about a record
/// of the file beside it, which the file alone does not know.
pub(super) fn check_again(
    shared: ProjectTableGuard,
    files: &[(PathBuf, String)],
    found: Vec<Vec<CheckDiagnostic>>,
    config: &MindcraftConfig,
    registry: &RuleRegistry,
    opts: &CheckOptions,
) -> Vec<Vec<CheckDiagnostic>> {
    // An own scope is built and used with nothing of the shared one installed.
    drop(shared);
    if files.len() < 2 {
        return found; // The table of one file is its own scope.
    }
    let mut dependents = Dependents::default();
    let is_refusal =
        |d: &CheckDiagnostic| d.phase == CheckPhase::TypeCheck && d.severity.is_error();
    let no_fmt = CheckOptions {
        run_fmt: false,
        ..opts.clone()
    };
    let again = files.iter().zip(found).map(|((path, source), found)| {
        if !found.iter().any(is_refusal) {
            return found;
        }
        let Some(scope) = dependents.own_scope(path, source) else {
            return found;
        };
        let (calls, typed) = match scope.of_package {
            true => Default::default(),
            false => built_in_calls(path, source, files),
        };
        if !scope.of_package && calls.is_empty() {
            return found;
        }
        let own = check_file(path, source, config, registry, &no_fmt);
        let refused = |all: &[CheckDiagnostic]| -> BTreeSet<_> {
            let refusals = all.iter().filter(|d| is_refusal(d));
            refusals.map(|d| (d.line, d.col)).collect()
        };
        let there = refused(&found);
        if !scope.of_package {
            let at_call = |d: &CheckDiagnostic| {
                let at = (d.line, d.col);
                let has = |all: &Places| all.iter().any(|[from, to]| *from <= at && at < *to);
                d.phase == CheckPhase::TypeCheck && has(&calls) && !has(&typed)
            };
            let own: Vec<_> = own.into_iter().filter(at_call).collect();
            if !refused(&own).is_subset(&there) {
                return found;
            }
            let others = found.into_iter().filter(|d| !at_call(d));
            return others.chain(own).collect();
        }
        if imports_nothing(path, source) && !refused(&own).is_subset(&there) {
            return found;
        }
        let fmt = found.into_iter().filter(|d| d.phase == CheckPhase::Fmt);
        fmt.chain(own).collect()
    });
    again.collect()
}
