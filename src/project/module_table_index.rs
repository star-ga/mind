// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The modules of a table, with an index from a function name to the modules that give it.

use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{ExportedFn, ModuleExports};

/// Name of a function -> (module path, position in its `exported_fns`), in the order of the paths.
type ByName = HashMap<String, Vec<(String, usize)>>;

/// The fields are private: each change of a module goes through `deref_mut`, which drops the
/// index, so that the next question builds it anew.
#[derive(Debug, Clone, Default)]
pub(super) struct Modules {
    map: HashMap<String, ModuleExports>,
    by_name: OnceLock<ByName>,
    /// Two tables with one number have the same modules: each change takes a new one, a copy
    /// keeps it.
    id: u64,
}

impl Deref for Modules {
    type Target = HashMap<String, ModuleExports>;

    fn deref(&self) -> &Self::Target {
        &self.map
    }
}

impl DerefMut for Modules {
    fn deref_mut(&mut self) -> &mut Self::Target {
        static LAST: AtomicU64 = AtomicU64::new(0);
        self.id = LAST.fetch_add(1, Ordering::Relaxed) + 1;
        self.by_name.take();
        &mut self.map
    }
}

impl Modules {
    /// The first function `name` of each module that has one, the modules in the order of their
    /// paths.
    pub(super) fn defining(&self, name: &str) -> &[(String, usize)] {
        let by_name = self.by_name.get_or_init(|| index(&self.map));
        by_name.get(name).map_or(&[][..], Vec::as_slice)
    }
}

impl super::ModuleTable {
    /// See [`Modules::id`].
    pub(crate) fn id(&self) -> u64 {
        self.modules.id
    }
}

/// Two modules give one function when their declarations are the same and, between two files,
/// their bodies hand on the same strings. A std module has no answer for that (the loader reads no
/// body of it): a call would lose its function for the text of another one.
impl PartialEq for ExportedFn {
    fn eq(&self, other: &Self) -> bool {
        let (one, two) = (&self.read_only_params, &other.read_only_params);
        self.name == other.name
            && self.type_params == other.type_params
            && self.param_types == other.param_types
            && self.ret_type == other.ret_type
            && (one.is_empty() || two.is_empty() || one == two)
    }
}

impl Eq for ExportedFn {}

impl super::ModuleTable {
    /// Has a module of the program a function or a constant without `pub`?
    pub(crate) fn has_unshown(&self) -> bool {
        let has = |m: &ModuleExports| !m.unshown.is_empty() && !m.module_path.starts_with("std.");
        self.modules.map.values().any(has)
    }

    /// Is the program one file?
    pub(crate) fn stands_alone(&self) -> bool {
        let of_program = |path: &&String| !path.starts_with("std.");
        self.modules.map.keys().filter(of_program).count() == 1
    }

    /// Has one a function or a constant without `pub` whose name `is` takes?
    pub(crate) fn any_unshown(&self, is: impl Fn(&str) -> bool) -> bool {
        let program = |m: &&ModuleExports| !m.module_path.starts_with("std.");
        let mut all = self.modules.map.values().filter(program);
        all.any(|m| m.unshown.iter().any(|name| is(name)))
    }

    /// The parameters of each function of the program whose name `is` takes: the module, the
    /// function, the names, and whether it is a method of an `impl`.
    pub(crate) fn parameters<'a>(
        &'a self,
        is: impl Fn(&str) -> bool + 'a,
    ) -> impl Iterator<Item = (&'a str, &'a str, &'a [String], bool)> {
        let mut keys: Vec<&String> = self.modules.map.keys().collect();
        keys.retain(|key| !key.trim_start_matches("crate.").starts_with("std."));
        keys.sort();
        let all = keys.into_iter().flat_map(|key| {
            let functions = self.modules.map[key].fn_params.iter();
            functions.map(move |(name, (names, of))| {
                (key.as_str(), name.as_str(), &names[..], of.is_some())
            })
        });
        all.filter(move |(_, name, ..)| is(name))
    }
}

fn index(map: &HashMap<String, ModuleExports>) -> ByName {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut by_name = ByName::new();
    for key in keys {
        for (at, function) in map[key].exported_fns.iter().enumerate() {
            let owners = by_name.entry(function.name.clone()).or_default();
            if owners.last().is_none_or(|(last, _)| last != key) {
                owners.push((key.clone(), at));
            }
        }
    }
    by_name
}

#[cfg(test)]
#[path = "module_table_index_tests.rs"]
mod tests;
