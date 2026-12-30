// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A call of the reader whose name a function in a `module` block has too: the modules whose
//! function the call means, and whether the two functions are one.

use std::collections::BTreeSet;

#[path = "block_compare.rs"]
pub(in crate::import_collision_gate) mod block_compare;
#[path = "block_types.rs"]
mod block_types;

use super::super::block_calls::block_reach::Outside;
use super::world::{Kind, World};
use crate::ast::{Module, Node};
use crate::project::module_table::members::functions_given;
use crate::project::one_read::Tree;
use crate::type_checker::nerve_walk;
use block_compare::{Seen, Verdict, functions};

pub(in crate::import_collision_gate) struct Others<'a> {
    world: World<'a>,
}

impl<'a> Others<'a> {
    pub(in crate::import_collision_gate) fn new(
        project: &'a [(String, impl Tree)],
        here: String,
        module: &'a Module,
    ) -> Self {
        Others {
            world: World::new(project, here, module),
        }
    }

    /// The modules of the function `name` that a call means behind the import that the written
    /// `word` names.
    pub(in crate::import_collision_gate) fn behind(
        &self,
        word: &str,
        name: &str,
    ) -> BTreeSet<String> {
        let reader = self.world.reader.as_str();
        let mut imported: Vec<&[String]> = Vec::new();
        for item in &self.world.units[reader].module.items {
            nerve_walk::walk(item, &mut |node| {
                let Node::Import { path, alias, .. } = node else {
                    return;
                };
                let last = path.last().map(String::as_str);
                if alias.as_deref() == Some(word) || path.join(".") == word || last == Some(word) {
                    imported.push(path.as_slice());
                }
            });
        }
        let targets: Vec<&str> = imported
            .iter()
            .filter_map(|path| self.world.target(reader, path))
            .collect();
        // An `extern "C"` function of the module is a member of it too.
        let mut owners: BTreeSet<String> = targets
            .iter()
            .copied()
            .filter(|target| self.declares_extern(target, name))
            .map(str::to_string)
            .collect();
        if owners.is_empty() && !imported.is_empty() {
            let declaring = self.world.declaring(reader, name, Some(word), Kind::Fn);
            owners = declaring.into_iter().map(str::to_string).collect();
        }
        if owners.is_empty() {
            // Given on by an export list, or an extern function given on.
            owners = imported
                .iter()
                .flat_map(|path| functions_given(&path.join("."), name))
                .collect();
        }
        owners
    }

    /// The calls that a module other than the reader can make into it.
    pub(in crate::import_collision_gate) fn outside_calls(&self) -> Outside {
        let mut out = Outside::default();
        for (path, unit) in &self.world.units {
            if *path == self.world.reader || path.starts_with("std.") {
                continue;
            }
            out.main |= unit.fns.contains_key("main");
            for item in &unit.module.items {
                nerve_walk::walk(item, &mut |node| match node {
                    // `T::m` is a method.
                    Node::Call { callee, .. } if callee.contains("::") => {
                        let last = callee.rsplit("::").next();
                        out.methods.extend(last.map(str::to_string));
                    }
                    // A bare call of a name that the module declares means its own.
                    Node::Call { callee, span, .. }
                        if !unit.fns.contains_key(callee.as_str())
                            || unit.qualifier(*span).is_some() =>
                    {
                        out.names.insert(callee.clone());
                    }
                    Node::MethodCall { method, .. } => {
                        out.methods.insert(method.clone());
                    }
                    // `use m.f` brings the function in, also under another name.
                    Node::Import { path, .. } if path.len() > 1 => {
                        out.names.extend(path.last().cloned());
                    }
                    _ => {}
                });
            }
        }
        out
    }

    pub(in crate::import_collision_gate) fn declares(&self, module: &str, name: &str) -> bool {
        let unit = self.world.units.get(module);
        unit.is_some_and(|unit| unit.fns.contains_key(name))
    }

    fn declares_extern(&self, module: &str, name: &str) -> bool {
        let Some(unit) = self.world.units.get(module) else {
            return false;
        };
        let mut found = false;
        for item in &unit.module.items {
            nerve_walk::walk(item, &mut |node| {
                if let Node::ExternBlock { fns, .. } = node {
                    found |= fns.iter().any(|f| f.name == name);
                }
            });
        }
        found
    }

    /// Do the function `name` of the reader and the one of `owner` have one text and one
    /// meaning? Then the call may reach either.
    pub(in crate::import_collision_gate) fn one_function(
        &self,
        name: &str,
        owner: &str,
    ) -> Verdict {
        let Some((owner, _)) = self.world.units.get_key_value(owner) else {
            return Verdict::Unknown;
        };
        let reader = self.world.reader.as_str();
        functions(&self.world, name, reader, owner, &mut Seen::new())
    }
}
