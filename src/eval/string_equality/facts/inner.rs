// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that stand in a function.
//!
//! No table of the module holds them, so a call of one is the call of a function that is not
//! known. What it is given still marks the type of its parameter: a null handle that an
//! `Option<i64>` of it takes is no record, and `==` would read through it.

use std::collections::BTreeMap;

use super::super::children_ref;
use super::super::elements::type_names::Judge;
use super::typed::opened;
use super::{Decls, Env, Fact, fn_key};
use crate::ast::{Node, TypeAnn};

/// The parameter types of each function in a body of `items`, by its name.
pub(super) fn params(items: &[&Node]) -> BTreeMap<String, Vec<Vec<TypeAnn>>> {
    let mut found: BTreeMap<String, Vec<Vec<TypeAnn>>> = BTreeMap::new();
    let mut pending: Vec<&Node> = items.iter().flat_map(|item| children_ref(item)).collect();
    while let Some(node) = pending.pop() {
        if let Node::FnDef(fd, _) = node {
            let types = fd.params.iter().map(|p| opened(&p.ty, &fd.type_params));
            let name = fn_key(&fd.name).to_string();
            found.entry(name).or_default().push(types.collect());
        }
        pending.extend(children_ref(node));
    }
    found
}

impl Decls {
    /// Mark the types of the parameters of the inner function `callee` that `facts` do not fit, and
    /// refuse an argument of another type where one function has that name.
    pub(in super::super) fn note_inner(
        &self,
        callee: &str,
        args: &[&Node],
        facts: &[Fact],
        env: &Env,
    ) {
        let types = self.inner.get(callee).into_iter().flatten();
        for (ty, fact) in types.flat_map(|types| types.iter().zip(facts)) {
            self.note_shape(&self.typed_fact(ty), fact);
        }
        if let Some([types]) = self.inner.get(callee).map(Vec::as_slice) {
            for (ty, given) in types.iter().zip(args.iter().copied().zip(facts)) {
                self.refuses_other_type(&self.typed_fact(ty), given, env, Judge::Kinds);
            }
        }
    }
}
