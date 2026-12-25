// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `main.K` after `import main;`: a constant of the root file, which the table has as `crate`.
//!
//! Lowering has the bare `K`. So the name reaches the root file only where neither the reading
//! function nor its file binds or declares it, and no other module of the program has it: there
//! the bare name would mean the other one, in silence. Those stay refused.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeSet;

use super::Written;
use crate::ast::{Module, Node, Pattern, Span};
use crate::project::active_module_table as active;
use crate::type_checker::nerve_walk::walk;

/// The names that a file binds.
#[derive(Default)]
pub(super) struct Bound {
    /// Outside of a function: each function sees them.
    file: BTreeSet<String>,
    /// The place of each function, and the names that it binds.
    functions: Vec<(Span, BTreeSet<String>)>,
}

impl Bound {
    pub(super) fn of(module: &Module) -> Self {
        let mut out = Self::default();
        for item in &module.items {
            match item {
                Node::FnDef(_, span) => out.functions.push((*span, bound(item))),
                Node::ImplBlock { methods, .. } => {
                    let places = methods.iter().map(|method| (method.span(), bound(method)));
                    out.functions.extend(places);
                }
                _ => out.file.extend(bound(item)),
            }
        }
        out
    }

    /// Can the bare `name` at `at` mean a name that this file binds? A place that lies in no
    /// function that is known here is asked of all of them.
    fn has(&self, name: &str, at: Span) -> bool {
        let around = |of: &Span| of.start() <= at.start() && at.end() <= of.end();
        let known = self.functions.iter().any(|(of, _)| around(of));
        let mut functions = self.functions.iter();
        self.file.contains(name)
            || functions.any(|(of, names)| (!known || around(of)) && names.contains(name))
    }
}

/// Each name that a parameter, a `let`, a loop, a pattern or a closure of `item` binds.
fn bound(item: &Node) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    walk(item, &mut |node| match node {
        Node::FnDef(f, _) => out.extend(f.params.iter().map(|p| p.name.clone())),
        Node::Closure(c, _) => out.extend(c.params.iter().map(|p| p.name.clone())),
        Node::Let { name, .. } => _ = out.insert(name.clone()),
        Node::LetTuple { names, .. } => out.extend(names.iter().cloned()),
        Node::For { var, .. } | Node::ForEach { var, .. } => _ = out.insert(var.clone()),
        Node::Match { arms, .. } => arms.iter().for_each(|arm| names(&arm.pattern, &mut out)),
        _ => {}
    });
    out
}

fn names(pattern: &Pattern, out: &mut BTreeSet<String>) {
    match pattern {
        Pattern::Ident(name) => _ = out.insert(name.clone()),
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().for_each(|part| names(part, out))
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().for_each(|(field, part)| {
            out.insert(field.clone());
            names(part, out);
        }),
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}

impl Written {
    /// Is `name` at `at`, written with `qualifier`, a constant of the root file, or one that it
    /// gives on, and nothing else that the bare name could mean? The value of a constant is
    /// lowered where it is read, so a read in one stays refused.
    pub(super) fn root_constant(&self, qualifier: &str, name: &str, at: Span) -> bool {
        let mine = self.bound.has(name, at) || self.constants.contains(name);
        !mine
            && !self.in_a_value(at)
            && self.is_root(qualifier)
            && active::with(|table| table.is_some_and(|t| t.root_has_constant(name)))
    }
}
