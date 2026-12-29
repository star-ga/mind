// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The names that the user image and the std seed share: the modules an image imports, and the
//! part of the image that a call in a reached seed body meets.

use super::super::admit::Admitted;
use super::super::consts;
use super::super::records::Records;
use super::super::types::{Callees, Check, Functions};
use super::{LaneSeed, Reached};
use crate::ast::{self, Node};
use std::collections::BTreeSet;

/// The `<m>` of each `import std.<m>` of `source`, at any depth.
pub(crate) fn imported_std_modules(source: &ast::Module) -> BTreeSet<&str> {
    let mut imported = BTreeSet::new();
    for item in &source.items {
        crate::type_checker::nerve_walk::walk(item, &mut |n| {
            if let Node::Import { path, .. } = n {
                if path.len() > 1 && path[0] == "std" {
                    imported.insert(path[1].as_str());
                }
            }
        });
    }
    imported
}

/// The part of the user image a seed body's calls collide with.
pub(super) struct Shadow {
    user: Functions,
    externs: Functions,
    records: Records,
}

impl Shadow {
    /// The chain a reached seed body resolves its calls against.
    pub(super) fn callees<'a>(&'a self, tier: &'a Functions) -> Callees<'a> {
        Callees {
            user: &self.user,
            externs: &self.externs,
            seed: tier,
            print: false,
            records: &self.records,
        }
    }
}

impl Reached<'_> {
    /// The user functions and admitted externs a seed body's calls collide
    /// with, and the seed declarations it binds. A seed body sees only these
    /// of the user image, so a user function or extern named like a reached
    /// seed function, or a function named like a bound seed declaration,
    /// refuses as `lane.call.ambiguous`; any other user name stays unknown to
    /// it. A user declaration of a bound seed declaration's name is the same
    /// symbol, not an ambiguity; the compiler decides whether they agree.
    /// `own_names`: the compiler gives a seed function a name of its own, so a
    /// seed body meets no user function with the name of a seed function.
    pub(super) fn shadow(&self, facts: &Admitted, own_names: bool) -> Shadow {
        let named = |table: &Functions, tier: bool| -> Functions {
            let meets =
                |n: &String| tier && self.tier.contains_key(n) || self.externs.contains_key(n);
            table
                .iter()
                .filter(|(name, _)| meets(name))
                .map(|(name, sig)| (name.clone(), sig.clone()))
                .collect()
        };
        let mut externs = named(&facts.externs, true);
        externs.extend(self.externs.clone());
        Shadow {
            user: named(&facts.user, !own_names),
            externs,
            records: self.records.clone(),
        }
    }
}

/// The names that `nodes` call.
pub(super) fn calls(nodes: &[Node], out: &mut BTreeSet<String>) {
    for node in nodes {
        crate::type_checker::nerve_walk::walk(node, &mut |n| {
            if let Node::Call { callee, .. } = n {
                out.insert(callee.clone());
            }
        });
    }
}

impl LaneSeed<'_> {
    /// [`consts::of_std`] for the compiler that keeps the names of std apart from those of a program.
    pub(super) fn constants(
        &self,
        module: usize,
        callees: Callees,
    ) -> Check<(consts::Globals, Vec<&Node>)> {
        if !self.own_names {
            return Ok(Default::default());
        }
        Ok(consts::of_std(self.parsed()?, module, callees))
    }
}
