// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of the arguments of a call of a function: each one is the name of the parameter at
//! its place, for a call gives its values by place. The question is which function the call
//! reaches: one of the program (a function inside a function has a name of its own here), else one
//! of an import, else one of std. A call that is written with a module asks that module. The
//! parser judges closures, methods and the functions of the file (`parser::lost::named`).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{ArgumentNames, Module, Node, Span};
use crate::diagnostics::Diagnostic;
use crate::parser::lost::named::{first_name, message, misnamed};
use crate::project::stdlib::bundled_module_ast;
use crate::test::std_import_fns::std_link_set::AMBIENT_STD;
use crate::type_checker::diag_from_span;

/// What the file says about its calls.
pub(super) struct Own<'m> {
    /// Each function of the program here, with the names of its parameters; `None`: two of them.
    fns: BTreeMap<&'m str, Option<Vec<&'m str>>>,
    /// The C functions that the file declares: a call of one is not judged.
    externs: BTreeSet<&'m str>,
    /// The places of the calls that are written with a module.
    written: BTreeSet<(usize, usize)>,
    /// The names that arguments are written with.
    names: &'m ArgumentNames,
}

impl<'m> Own<'m> {
    pub(super) fn of(module: &'m Module) -> Self {
        let written = module.spelling.call_qualifiers.iter();
        let mut own = Own {
            fns: BTreeMap::new(),
            externs: BTreeSet::new(),
            written: written.map(|(at, _)| (at.start(), at.end())).collect(),
            names: &module.spelling.argument_names,
        };
        own.add(&module.items);
        own
    }

    fn add(&mut self, items: &'m [Node]) {
        for item in items {
            match item {
                // The function of a closure is written by no source, and it takes its capture too.
                Node::FnDef(function, _) if !function.name.starts_with("__cl") => {
                    let name = function.name.as_str();
                    let params = function.params.iter().map(|p| p.name.as_str());
                    let first = !self.fns.contains_key(name);
                    self.fns.insert(name, first.then(|| params.collect()));
                }
                Node::ExternBlock { fns, .. } => {
                    self.externs.extend(fns.iter().map(|f| f.name.as_str()));
                }
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }
}

/// Refuse the call of `callee` at `span` when an argument has the name of another parameter.
pub(super) fn check(
    (callee, args, span): (&str, &[Node], Span),
    own: &Own<'_>,
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    if first_name(src, own.names, args).is_none() {
        return;
    }
    let judge = |params: &[&str], errors: &mut Vec<Diagnostic>| {
        if let Some((at, name, param)) = misnamed(src, own.names, args, params) {
            let (said, at) = (message(name, param), args[at].span());
            errors.push(diag_from_span(src, file, said, at, "E1107"));
        }
    };
    if !own.written.contains(&(span.start(), span.end())) {
        match own.fns.get(callee) {
            Some(Some(params)) => return judge(params, errors),
            Some(None) => return,
            None if own.externs.contains(callee) => return,
            None => {}
        }
    }
    if let Some(params) = elsewhere(callee, span) {
        let params: Vec<&str> = params.iter().map(String::as_str).collect();
        judge(&params, errors);
    }
}

/// The names of the parameters of the function of another file that the call means.
fn elsewhere(callee: &str, span: Span) -> Option<Vec<String>> {
    #[cfg(feature = "cross-module-imports")]
    {
        use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
        match lookup_qualified_fn(span, callee) {
            QualifiedFn::Found(_, function) => return Some(function.param_names),
            QualifiedFn::Missing => return None,
            QualifiedFn::Bare => {}
        }
        if let Some(function) = crate::type_checker::cm_lookup_fn(callee) {
            return Some(function.param_names);
        }
    }
    let _ = span;
    AMBIENT_STD.iter().find_map(|module| {
        let items = bundled_module_ast(module)?.items.iter();
        let mut found = items.filter_map(|item| match item {
            Node::FnDef(function, _) if function.name == callee => {
                let names = function.params.iter().map(|p| p.name.clone());
                Some(names.collect())
            }
            _ => None,
        });
        found.next()
    })
}
