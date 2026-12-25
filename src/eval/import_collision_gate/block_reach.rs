// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The calls of a file that something which runs can make.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node};
use crate::eval::lower::imported_instances;
use crate::type_checker::nerve_walk;

/// The declarations of the file, also those of its `module` blocks.
fn flatten<'a>(items: &'a [Node], out: &mut Vec<&'a Node>) {
    for item in items {
        match item {
            Node::Block { stmts, .. } => flatten(stmts, out),
            _ => out.push(item),
        }
    }
}

/// What the other modules of the program call: functions by name, and methods, and whether one of
/// them has the `main` that starts the program.
#[derive(Default)]
pub(in crate::import_collision_gate) struct Outside {
    pub(in crate::import_collision_gate) names: BTreeSet<String>,
    pub(in crate::import_collision_gate) methods: BTreeSet<String>,
    pub(in crate::import_collision_gate) main: bool,
}

/// The places of the calls that are reached from outside: from `main`, an exported function, a
/// function that another module calls or that has an attribute which shows it, and from code
/// outside of the functions. A `pub` function starts something only in a program without `main`.
pub(super) fn reached(module: &Module, outside: &Outside) -> BTreeSet<(usize, usize)> {
    let mut items = Vec::new();
    flatten(&module.items, &mut items);
    let mut fns: BTreeMap<&str, Vec<&Node>> = BTreeMap::new();
    let mut exported: BTreeSet<&str> = BTreeSet::new();
    for &item in &items {
        match item {
            Node::FnDef(fd, _) => fns.entry(&fd.name).or_default().push(item),
            Node::Export { names, .. } => exported.extend(names.iter().map(String::as_str)),
            _ => {}
        }
    }
    let library = !outside.main && !fns.contains_key("main");
    let called = |name: &str| {
        let method = |method: &String| name.ends_with(&format!("_{method}"));
        outside.names.contains(name) || outside.methods.iter().any(method)
    };
    let mut pending: Vec<&Node> = items
        .into_iter()
        .filter(|item| match item {
            Node::FnDef(fd, _) => {
                fd.name == "main"
                    || (fd.is_pub && library)
                    || exported.contains(fd.name.as_str())
                    || called(&fd.name)
                    || (fd.attrs.iter())
                        .any(|a| !["test", "deterministic", "q16"].contains(&&*a.name))
            }
            _ => true,
        })
        .collect();
    let mut taken: BTreeSet<&str> = BTreeSet::new();
    let (mut calls, mut dead) = (BTreeSet::new(), BTreeSet::new());
    while let Some(item) = pending.pop() {
        nerve_walk::walk(item, &mut |node| {
            imported_instances::never_run(node, &mut dead);
            let (name, method): (&str, Option<&str>) = match node {
                Node::Call { callee, span, .. } => {
                    calls.insert((span.start(), span.end()));
                    (callee, callee.rsplit_once("::").map(|(_, last)| last))
                }
                Node::Lit(Literal::Ident(name), _) => (name, None),
                Node::MethodCall { method, .. } => (method, Some(method)),
                _ => return,
            };
            // A method of a `trait` or `impl` is the function `<type>_<method>` here.
            if let Some(method) = method {
                let end = format!("_{method}");
                for (&of_type, found) in &fns {
                    if of_type.ends_with(&end) && taken.insert(of_type) {
                        pending.extend(found.iter().copied());
                    }
                }
            }
            if taken.insert(name) {
                pending.extend(fns.get(name).into_iter().flatten().copied());
            }
        });
    }
    calls.difference(&dead).copied().collect()
}
