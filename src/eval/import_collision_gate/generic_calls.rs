// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A generic function has no symbol: only the module that declares it makes its instances. In
//! an executable it makes the ones its readers ask for (`lower::imported_instances`). Any other
//! call reached the linker as an undefined symbol, or took a function of the same name of a
//! third module. The build refuses it by name; `mindc test` runs it.
//!
//! deferred: would cover other type arguments than i64, f64 and bool, templates that call a
//! generic function, and libraries; refused until an instance of each is proven.

use std::collections::BTreeSet;

use crate::ast::{Module, Node, Span as AstSpan};
use crate::diagnostics::{Diagnostic, Span};
use crate::eval::lower::imported_instances;
use crate::project::active_module_table::{self as table, QualifiedFn};

const HELP: &str = "declare the function with concrete types, or declare the generic function in the module that calls it";

/// One refusal for each lowered call of `module` that reaches a generic function of another one.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let any_generic = table::with(|active| {
        active.is_some_and(|t| {
            let mut all = t.all_exported_fns().into_iter();
            all.any(|f| !f.type_params.is_empty())
        })
    });
    if !any_generic {
        return Vec::new();
    }
    let _scope = crate::type_checker::cross_module_types::seen::file_scope(module);
    let owner = crate::qualified_enums::current_module_path();
    let mut own = BTreeSet::new();
    let mut templates = Vec::new();
    let mut calls = Vec::new();
    let mut unused = BTreeSet::new();
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
            Node::FnDef(fd, _) => {
                own.insert(fd.name.as_str());
                if !fd.type_params.is_empty() {
                    templates.push((fd.name.as_str(), node));
                }
            }
            Node::ExternBlock { fns, .. } => own.extend(fns.iter().map(|f| f.name.as_str())),
            Node::Call { callee, span, .. } => calls.push((callee.as_str(), *span)),
            _ => imported_instances::never_run(node, &mut unused),
        });
    }
    // A template body is lowered only when a chain of calls leads to it from outside the
    // templates: one that only itself or an unused template calls has no instance.
    let mut bodies: Vec<(&str, Vec<(&str, AstSpan)>)> = Vec::new();
    for (name, node) in templates {
        let mut inner = Vec::new();
        crate::type_checker::nerve_walk::walk(node, &mut |child| {
            if let Node::Call { callee, span, .. } = child {
                inner.push((callee.as_str(), *span));
            }
        });
        bodies.push((name, inner));
    }
    let at = |span: &AstSpan| (span.start(), span.end());
    let inside: BTreeSet<(usize, usize)> = bodies
        .iter()
        .flat_map(|(_, inner)| inner.iter().map(|(_, span)| at(span)))
        .collect();
    let mut reached: BTreeSet<&str> = calls
        .iter()
        .filter(|(_, span)| !inside.contains(&at(span)))
        .map(|(callee, _)| *callee)
        .collect();
    while let Some(found) = bodies.iter().position(|(name, _)| reached.contains(name)) {
        let (_, inner) = bodies.swap_remove(found);
        reached.extend(inner.iter().map(|(callee, _)| *callee));
    }
    for (_, inner) in &bodies {
        unused.extend(inner.iter().map(|(_, span)| at(span)));
    }
    calls
        .into_iter()
        .filter(|(_, span)| !unused.contains(&(span.start(), span.end())))
        .filter_map(|(callee, span)| {
            let declared = declaring_module(callee, span, owner.as_deref(), &own)?;
            if imported_instances::planned(span, &declared) {
                return None;
            }
            let message = format!(
                "call to the generic function `{callee}` of module `{declared}`: a generic \
                 function has no compiled instance outside the module that declares it"
            );
            let place = Span::from_offsets(src, span.start(), span.end(), file);
            Some(
                Diagnostic::error("lower", "lower::imported_generic", message)
                    .with_span(place)
                    .with_help(HELP),
            )
        })
        .collect()
}

/// The other module whose generic function the call `callee` at `span` reaches.
pub(crate) fn declaring_module(
    callee: &str,
    span: AstSpan,
    owner: Option<&str>,
    own: &BTreeSet<&str>,
) -> Option<String> {
    let (declared, function) = match table::lookup_qualified_fn(span, callee) {
        QualifiedFn::Found(declared, function) => (Some(declared), function),
        // A written module that only passes the function on is read as the bare name.
        QualifiedFn::Missing if table::qualified_owner(span).flatten().is_none() => return None,
        QualifiedFn::Bare | QualifiedFn::Missing => {
            if own.contains(callee) {
                return None;
            }
            table::lookup_visible_fn_owned(owner, callee)?
        }
    };
    let declared = declared?;
    (!function.type_params.is_empty() && Some(declared.as_str()) != owner).then_some(declared)
}
