// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The names that the user image and the std seed share: the modules an image imports, the records
//! of the seed, and the part of the image that a call in a reached seed body meets.

use super::super::admit::Admitted;
use super::super::consts;
use super::super::records::Records;
use super::super::signature::signature;
use super::super::types::{Callees, Check, Functions, Signature};
use super::{LaneSeed, Reached};
use crate::ast::{self, FnDefData, Node, TypeAnn};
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

/// The records that the seed declares, for a compiler that takes records.
pub(super) fn std_records(seed: &LaneSeed) -> Check<BTreeSet<String>> {
    let items = seed
        .parsed()?
        .declarations()
        .into_iter()
        .flat_map(|module| &module.items);
    let records = items.filter_map(|item| match item {
        Node::StructDef { name, .. } if seed.records => Some(name.clone()),
        _ => None,
    });
    Ok(records.collect())
}

/// The records that the text of the std module `module` reads the fields of: its own, and those of
/// the modules that it imports. `parsed` are the texts of `modules`.
pub(super) fn seen_records<'s>(
    module: &'s ast::Module,
    modules: &[&str],
    parsed: &[&'s ast::Module],
) -> impl Iterator<Item = &'s Node> {
    let imported = imported_std_modules(module);
    let given = modules.iter().zip(parsed);
    let given = given.filter(|(name, _)| imported.contains(*name));
    let others: Vec<&'s ast::Module> = given.map(|(_, text)| *text).collect();
    let mut names = BTreeSet::new();
    let texts = std::iter::once(module).chain(others);
    texts.flat_map(|text| &text.items).filter(
        move |item| matches!(item, Node::StructDef { name, .. } if names.insert(name.as_str())),
    )
}

/// The signature of the seed function `def` for a program: a record of `std_records` in it is one
/// that the program hands on (`Records::declare_closed`).
pub(super) fn seen(
    def: &FnDefData,
    std_records: &BTreeSet<String>,
    records: &mut Records,
) -> Check<Signature> {
    let types = def.params.iter().map(|param| &param.ty);
    for ty in types.chain(&def.ret_type) {
        if let TypeAnn::Named(name) = ty {
            if name != "String" && std_records.contains(name) {
                records.declare_closed(name);
            }
        }
    }
    signature(def, records)
}

/// The modules that `imported` give on with `pub import`, and those that these give on. `parsed`
/// are the texts of `modules`.
pub(super) fn given_on<'s>(
    imported: &BTreeSet<&str>,
    modules: &[&str],
    parsed: &[&'s ast::Module],
) -> BTreeSet<&'s str> {
    let mut given = BTreeSet::new();
    let mut open: Vec<&str> = imported.iter().copied().collect();
    while let Some(module) = open.pop() {
        let place = modules.iter().position(|m| *m == module);
        for item in place
            .and_then(|at| parsed.get(at).copied())
            .into_iter()
            .flat_map(|m| &m.items)
        {
            if let Node::Import {
                path, public: true, ..
            } = item
            {
                if path.len() == 2 && path[0] == "std" && given.insert(path[1].as_str()) {
                    open.push(&path[1]);
                }
            }
        }
    }
    given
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
            records: self.words.clone(),
        }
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
        Ok(consts::of_std(
            &self.parsed()?.declarations(),
            module,
            callees,
        ))
    }
}
