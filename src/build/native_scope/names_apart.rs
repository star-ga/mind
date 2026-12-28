// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The native image has one function for a name. A call that the compiler answers, as `max(a, b)`,
//! would run a function without `pub` of another file of the program there: such a program is
//! refused, and the place to change is named.

use std::collections::{BTreeMap, BTreeSet};

use super::{NativeSource, ScopeRefusal, captured_text, refuse};
use crate::ast::{Module, Node};
use crate::type_checker::nerve_walk::walk;
use crate::type_checker::resolve::BARE_BUILTINS;

/// The functions of a module, with their `pub`, and the names of the compiler that it calls.
fn names(module: &Module) -> (BTreeMap<String, bool>, BTreeSet<String>) {
    let (mut own, mut called) = (BTreeMap::new(), BTreeSet::new());
    for item in &module.items {
        walk(item, &mut |node| match node {
            Node::FnDef(f, _) => _ = own.insert(f.name.clone(), f.is_pub),
            Node::Call { callee, .. } if BARE_BUILTINS.contains(&callee.as_str()) => {
                called.insert(callee.clone());
            }
            _ => {}
        });
    }
    called.retain(|name| !own.contains_key(name));
    (own, called)
}

pub(super) fn check(sources: &[NativeSource]) -> Result<(), ScopeRefusal> {
    if sources.len() < 2 {
        return Ok(());
    }
    let mut all = Vec::new();
    for source in sources {
        if let Ok(module) = crate::parser::parse(captured_text(&source.source, source)?) {
            all.push((&source.module_path, names(&module)));
        }
    }
    for (caller, (_, called)) in &all {
        for name in called {
            let private = |(_, (own, _)): &&(_, (BTreeMap<_, _>, _))| own.get(name) == Some(&false);
            let Some((owner, _)) = all.iter().find(private) else {
                continue;
            };
            return refuse(
                "scope.private_function_name",
                format!(
                    "module `{caller}` calls `{name}` of the language, and module `{owner}` has a \
                     function `{name}` without `pub`: the native image has one function for a \
                     name, so give the function of `{owner}` another name"
                ),
            );
        }
    }
    Ok(())
}
