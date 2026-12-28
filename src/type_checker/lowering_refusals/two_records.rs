// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of the file and one of an import with one name, `List` and `store.List`, that both
//! have the function `list_add`: `x.add(..)` can mean the wrong one, as the result of a function
//! of the import says `List` alone. A warning at the function of the file. It refuses nothing.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::Refusal;
use crate::ast::{Module, Node};
use crate::diagnostics::TWO_RECORDS_CODE;
use crate::project::active_module_table::{exports, withheld};
use crate::qualified_enums::{canonical_module, current_module_path};

pub(super) fn refusals(module: &Module) -> Vec<Refusal> {
    let mut found = Vec::new();
    let records = module.items.iter().filter_map(|item| match item {
        Node::StructDef { name, .. } => Some(name.as_str()),
        _ => None,
    });
    let imports = current_module_path().and_then(|path| {
        let file = canonical_module(&path);
        crate::ir::with_global_enums(|g| g.qualified.module_imports.get(&file).cloned())
    });
    if imports.is_none() {
        return found;
    }
    let records: Vec<(String, &str)> = records.map(|name| (name.to_lowercase(), name)).collect();
    let gives = |of: &str, name: &str| exports(of, name) == Some(true) || withheld(of, name);
    for item in &module.items {
        let Node::FnDef(function, span) = item else {
            continue;
        };
        let method_of = |(prefix, _): &&(String, &str)| {
            let rest = function.name.strip_prefix(prefix.as_str());
            rest.is_some_and(|rest| rest.starts_with('_'))
        };
        let Some((_, record)) = records.iter().find(method_of) else {
            continue;
        };
        let other = imports
            .iter()
            .flatten()
            .map(|import| canonical_module(import));
        let mut other = other.filter(|of| !of.starts_with("crate.std."));
        let Some(of) = other.find(|of| gives(of, record) && gives(of, &function.name)) else {
            continue;
        };
        let (name, of) = (&function.name, of.trim_start_matches("crate."));
        let method = &name[record.len() + 1..];
        found.push(Refusal {
            code: TWO_RECORDS_CODE,
            message: format!(
                "this file and `{of}` both have a record `{record}` with a function `{name}`: \
                 `value.{method}(..)` can call the wrong one of them"
            ),
            help: "rename one of the two records, or call the function by its name and module",
            span: *span,
        });
    }
    found
}
