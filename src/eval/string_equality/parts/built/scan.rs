// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the proof of a built value reads before it starts: the functions of the module, and how
//! each name of a function is bound.

use std::collections::{BTreeMap, BTreeSet};

use super::super::super::children_ref;
use super::super::super::facts::fn_key;
use super::Proof;
use crate::ast::{FnDefData, Literal, Node, Pattern};

/// The values that each local of a function is bound to; `None` for one that is bound another way.
pub(super) type Binds<'a> = BTreeMap<&'a str, Option<Vec<&'a Node>>>;

/// What the walk of the bodies finds beside the bindings.
#[derive(Default)]
pub(super) struct Seen<'a> {
    /// The length of each written tuple.
    pub(super) lengths: BTreeSet<usize>,
    /// The names of the functions that stand in a function.
    pub(super) inner: BTreeSet<&'a str>,
}

pub(super) struct Items<'a> {
    pub(super) functions: Vec<&'a FnDefData>,
    pub(super) globals: BTreeSet<&'a str>,
    /// The names of the foreign functions: a call of one may be no call of an own function.
    pub(super) foreign: BTreeSet<&'a str>,
}

/// The functions and the names of the module-level bindings of `runs`, each by its source name:
/// `mindc test` qualifies the items of an imported module with their owner.
pub(super) fn items<'a>(runs: &[&'a [Node]]) -> Items<'a> {
    let (mut functions, mut globals, mut foreign) = (Vec::new(), BTreeSet::new(), BTreeSet::new());
    let mut pending: Vec<&'a Node> = runs.iter().flat_map(|run| run.iter()).collect();
    while let Some(node) = pending.pop() {
        match node {
            Node::FnDef(fd, _) => functions.push(&**fd),
            Node::Block { stmts, .. } => pending.extend(stmts),
            Node::ImplBlock { methods, .. } => pending.extend(methods),
            Node::Let { name, .. } | Node::Const { name, .. } => {
                globals.insert(fn_key(name));
            }
            Node::LetTuple { names, .. } => globals.extend(names.iter().map(|name| fn_key(name))),
            Node::ExternBlock { fns, .. } => foreign.extend(fns.iter().map(|f| f.name.as_str())),
            _ => {}
        }
    }
    Items {
        functions,
        globals,
        foreign,
    }
}

impl<'a> Proof<'a, '_> {
    /// How each name of `fd` is bound, also in its closures and in its inner functions: the
    /// operands there are judged with these bindings, so their parameters are no local of `fd`.
    pub(super) fn bindings(&self, fd: &'a FnDefData, seen: &mut Seen<'a>) -> Binds<'a> {
        let mut binds = Binds::new();
        for param in &fd.params {
            binds.insert(&param.name, None);
        }
        let mut pending: Vec<&'a Node> = fd.body.iter().collect();
        while let Some(node) = pending.pop() {
            match node {
                Node::Let { name, value, .. }
                | Node::Const { name, value, .. }
                | Node::Assign { name, value, .. } => {
                    let entry = binds.entry(name.as_str());
                    if let Some(values) = entry.or_insert_with(|| Some(Vec::new())) {
                        values.push(&**value);
                    }
                }
                Node::LetTuple { names, .. } => {
                    for name in names {
                        binds.insert(name, None);
                    }
                }
                Node::For { var, .. } | Node::ForEach { var, .. } => {
                    binds.insert(var, None);
                }
                Node::Match { arms, .. } => {
                    for arm in arms {
                        self.pattern_names(&arm.pattern, &mut binds);
                    }
                }
                Node::Closure(data, _) => {
                    for param in &data.params {
                        binds.insert(&param.name, None);
                    }
                }
                Node::Tuple { elements, .. } if elements.len() > 1 => {
                    seen.lengths.insert(elements.len());
                }
                Node::FnDef(inner, _) => {
                    seen.inner.insert(fn_key(&inner.name));
                    for param in &inner.params {
                        binds.insert(&param.name, None);
                    }
                }
                Node::Ref { inner, .. } => {
                    if let Node::Lit(Literal::Ident(name), _) = &**inner {
                        binds.insert(name, None);
                    }
                }
                _ => {}
            }
            pending.extend(children_ref(node));
        }
        binds
    }

    /// Mark each name that `pattern` binds; the name of a variant binds nothing.
    fn pattern_names(&self, pattern: &'a Pattern, binds: &mut Binds<'a>) {
        match pattern {
            Pattern::Ident(name) => {
                if self.decls.builtin_variant(name).is_none() && !self.decls.local_variant(name) {
                    binds.insert(name, None);
                }
            }
            Pattern::Tuple(args) | Pattern::EnumVariant { args, .. } => {
                for arg in args {
                    self.pattern_names(arg, binds);
                }
            }
            Pattern::EnumStruct { fields, .. } => {
                for (_, part) in fields {
                    self.pattern_names(part, binds);
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}
