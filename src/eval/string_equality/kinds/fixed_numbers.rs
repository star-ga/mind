// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The numbers of the names that never change, for a cast to an enum and a place of one.

use std::collections::{BTreeMap, BTreeSet};

use super::super::facts::site;
use crate::ast::{Module, Node};
use crate::opt::fold::const_int;
use crate::type_checker::nerve_walk;

/// The number of each `let` without `mut` that is made of a literal, by the place of its name. A
/// name that the module assigns too, in whatever scope, is left out.
pub(in super::super) fn of(module: &Module) -> BTreeMap<usize, i64> {
    let (mut found, mut assigned) = (Vec::new(), BTreeSet::new());
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| match node {
            Node::Let {
                name,
                mutable: false,
                value,
                ..
            } => found.extend(const_int(value).map(|n| (name, n))),
            Node::Assign { name, .. } => _ = assigned.insert(name),
            _ => {}
        });
    }
    found.retain(|(name, _)| !assigned.contains(name));
    let sites = found.into_iter().map(|(name, n)| (site(name), n));
    sites.collect()
}
