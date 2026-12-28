// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the checks of `match` need to know of the file beside its enums.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{ArgumentNames, FnDefData, Literal, Node, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_ref;
use crate::parser::unit_variants::{Enums, walk};

/// Does `node` read the variable `name`?
pub(super) fn reads(node: &Node, name: &str) -> bool {
    match node {
        Node::Lit(Literal::Ident(read), _) => read == name,
        _ => node_children_ref(node).into_iter().any(|n| reads(n, name)),
    }
}

/// What the pass needs to know of the file beside its enums.
#[derive(Default)]
pub(in crate::parser) struct Names {
    pub(super) consts: BTreeSet<String>,
    /// Functions, which a call can mean instead of a variant.
    pub(super) fns: BTreeSet<String>,
    /// The `let`s that a call can mean so, each with the items around it: a function does not see
    /// the `let` of another one.
    lets: BTreeMap<String, Vec<Span>>,
    /// An import can bring a function with the name of a variant.
    pub(super) imports: bool,
    /// The matches that end a function at the top level; the type checker reads those.
    pub(super) tails: BTreeSet<usize>,
    /// The matches on a parameter, with the type that the parameter is declared with.
    pub(super) typed: BTreeMap<usize, String>,
    /// The names that arguments are written with.
    pub(super) arguments: ArgumentNames,
}

impl Names {
    pub(in crate::parser) fn of(items: &mut [Node], arguments: &ArgumentNames) -> Self {
        let mut names = Names {
            arguments: arguments.clone(),
            ..Names::default()
        };
        for item in items {
            if let Node::FnDef(function, _) = item {
                if let Some(Node::Match { span, .. }) = function.body.last() {
                    names.tails.insert(span.start());
                }
            }
            let around = item.span();
            walk(item, &mut |node| match node {
                Node::Const { name, .. } | Node::ExternConst { name, .. } => {
                    names.consts.insert(name.clone());
                }
                Node::FnDef(function, _) => {
                    names.fns.insert(function.name.clone());
                    names.declared(function);
                }
                Node::Let { name, .. } => {
                    let places = names.lets.entry(name.clone()).or_default();
                    if places.last() != Some(&around) {
                        places.push(around);
                    }
                }
                Node::ExternBlock { fns, .. } => {
                    names.fns.extend(fns.iter().map(|f| f.name.clone()));
                }
                Node::Import { .. } => names.imports = true,
                _ => {}
            });
        }
        names
    }

    /// Can the call of `name` at `span` mean a function or a `let`, and no variant?
    pub(super) fn calls(&self, name: &str, span: Span) -> bool {
        let holds = |around: &Span| around.start() <= span.start() && span.end() <= around.end();
        self.fns.contains(name)
            || (self.lets.get(name)).is_some_and(|places| places.iter().any(holds))
    }

    /// A parameter keeps its declared type while no other binding takes its name.
    fn declared(&mut self, function: &mut FnDefData) {
        let mut typed = BTreeMap::new();
        for param in &function.params {
            if let TypeAnn::Named(name) = &param.ty {
                typed.insert(param.name.clone(), name.clone());
            }
        }
        if typed.is_empty() {
            return;
        }
        let mut matches = Vec::new();
        for item in &mut function.body {
            walk(item, &mut |node| match node {
                Node::Let { name, .. } => _ = typed.remove(name),
                Node::LetTuple { names, .. } => names.iter().for_each(|n| _ = typed.remove(n)),
                Node::For { var, .. } | Node::ForEach { var, .. } => _ = typed.remove(var),
                Node::Closure(closure, _) => closure.params.iter().for_each(|p| {
                    typed.remove(&p.name);
                }),
                Node::Match {
                    scrutinee,
                    arms,
                    span,
                } => {
                    arms.iter().for_each(|arm| unbind(&arm.pattern, &mut typed));
                    if let Node::Lit(Literal::Ident(name), _) = &**scrutinee {
                        matches.push((span.start(), name.clone()));
                    }
                }
                _ => {}
            });
        }
        let found = matches.into_iter();
        self.typed
            .extend(found.filter_map(|(at, name)| Some((at, typed.get(&name)?.clone()))));
    }
}

/// The names that a pattern binds hide a parameter.
fn unbind(pattern: &Pattern, typed: &mut BTreeMap<String, String>) {
    match pattern {
        Pattern::Ident(name) => _ = typed.remove(name),
        Pattern::Tuple(parts) => parts.iter().for_each(|p| unbind(p, typed)),
        Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| unbind(p, typed)),
        Pattern::EnumStruct { fields, .. } => fields.iter().for_each(|(_, p)| unbind(p, typed)),
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}

impl Enums<'_, '_> {
    /// Is `owner` the enum of an import that the type name `declared`, a built-in one without type
    /// arguments, means?
    pub(super) fn meant(&self, declared: &str, owner: &str) -> bool {
        self.imported(declared) && owner.rsplit([':', '.']).next() == Some(declared)
    }

    /// Has the variant `key`, `Result::Ok`, another meaning that this parse does not know? Without
    /// the scope of the project an import can bring an enum of that name with other parts. The
    /// lowering counts them, as it knows the type of the matched value.
    pub(super) fn unknown(&self, key: &str) -> bool {
        let owner = key.split("::").next().unwrap_or(key);
        self.imported(owner) && self.p.enum_scope.is_empty()
    }
}
