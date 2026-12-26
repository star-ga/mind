// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of the arguments of a call of a function in another file or in std: each one is the
//! name of the parameter at its place, for a call gives its values by place. The parser judges the
//! calls of the functions of the file (`parser::lost::named`).

use crate::ast::{Node, Span};
use crate::diagnostics::Diagnostic;
use crate::parser::lost::named::{first_name, message, misnamed};
use crate::project::stdlib::bundled_module_ast;
use crate::test::std_import_fns::std_link_set::AMBIENT_STD;
use crate::type_checker::diag_from_span;

/// Refuse the call of `callee` at `span` when an argument has the name of another parameter.
pub(super) fn check(
    (callee, args, span): (&str, &[Node], Span),
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    if first_name(src, args).is_none() {
        return;
    }
    let Some(params) = parameters(callee, span) else {
        return;
    };
    let params: Vec<&str> = params.iter().map(String::as_str).collect();
    if let Some((at, name, param)) = misnamed(src, args, &params) {
        let (said, at) = (message(name, param), args[at].span());
        errors.push(diag_from_span(src, file, said, at, "E1107"));
    }
}

/// The names of the parameters of the function that the call means.
fn parameters(callee: &str, span: Span) -> Option<Vec<String>> {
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
