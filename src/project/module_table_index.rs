// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The modules of a table, with an index from a function name to the modules that give it.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::{ExportedFn, ModuleExports};

/// Name of a function -> (module path, position in its `exported_fns`), in the order of the paths.
type ByName = HashMap<String, Vec<(String, usize)>>;
type Map = HashMap<String, Arc<ModuleExports>>;

/// The fields are private: each change of a module goes through [`Modules::change`], which drops
/// the index, so that the next question builds it anew. A copy shares the modules and the index
/// until one of the two changes.
#[derive(Debug, Clone, Default)]
pub(super) struct Modules {
    map: Arc<Map>,
    index: Arc<OnceLock<Index>>,
    /// Two tables with one number have the same modules: each change takes a new one, a copy
    /// keeps it.
    id: u64,
}

#[derive(Debug, Default)]
struct Index {
    by_name: ByName,
    /// Name in `exported` -> the paths of its modules, in their order.
    by_symbol: HashMap<String, Vec<String>>,
    /// The last part of a module path -> the paths that end so, in their order.
    by_ending: HashMap<String, Vec<String>>,
}

impl Modules {
    pub(super) fn get(&self, path: &str) -> Option<&ModuleExports> {
        self.shared(path).map(|module| &**module)
    }

    pub(super) fn shared(&self, path: &str) -> Option<&Arc<ModuleExports>> {
        self.map.get(path)
    }

    pub(super) fn len(&self) -> usize {
        self.map.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub(super) fn keys(&self) -> impl Iterator<Item = &String> {
        self.map.keys()
    }

    pub(super) fn values(&self) -> impl Iterator<Item = &ModuleExports> {
        self.map.values().map(|module| &**module)
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (&String, &ModuleExports)> {
        self.map.iter().map(|(path, module)| (path, &**module))
    }

    fn change(&mut self) -> &mut Map {
        static LAST: AtomicU64 = AtomicU64::new(0);
        self.id = LAST.fetch_add(1, Ordering::Relaxed) + 1;
        self.index = Arc::default();
        Arc::make_mut(&mut self.map)
    }

    pub(super) fn insert(&mut self, path: String, module: Arc<ModuleExports>) {
        self.change().insert(path, module);
    }

    #[cfg(test)]
    pub(super) fn remove(&mut self, path: &str) {
        self.change().remove(path);
    }

    #[cfg(feature = "std-surface")]
    pub(super) fn get_mut(&mut self, path: &str) -> Option<&mut ModuleExports> {
        self.change().get_mut(path).map(Arc::make_mut)
    }

    pub(super) fn values_mut(&mut self) -> impl Iterator<Item = &mut ModuleExports> {
        self.change().values_mut().map(Arc::make_mut)
    }

    /// The first function `name` of each module that has one, the modules in the order of their
    /// paths.
    pub(super) fn defining(&self, name: &str) -> &[(String, usize)] {
        let found = self.index().by_name.get(name);
        found.map_or(&[][..], Vec::as_slice)
    }

    /// The path of each module that exports a value or a type `name`, in their order.
    pub(super) fn exporting(&self, name: &str) -> &[String] {
        let found = self.index().by_symbol.get(name);
        found.map_or(&[][..], Vec::as_slice)
    }

    /// The modules whose path has the last part `ending`, in the order of their paths.
    pub(super) fn ending(&self, ending: &str) -> impl Iterator<Item = &Arc<ModuleExports>> {
        let found = self.index().by_ending.get(ending);
        found.into_iter().flatten().map(|path| &self.map[path])
    }

    fn index(&self) -> &Index {
        self.index.get_or_init(|| index(&self.map))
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
    /// Each exported name with the paths of its modules, in no order.
    pub(crate) fn exported_symbols(&self) -> impl Iterator<Item = (&String, &[String])> {
        let all = self.modules.index().by_symbol.iter();
        all.map(|(name, owners)| (name, owners.as_slice()))
    }

    /// Each module, in the order of the paths.
    #[cfg(test)]
    pub(crate) fn all_modules(&self) -> Vec<&ModuleExports> {
        let mut all: Vec<_> = self.modules.values().collect();
        all.sort_by_key(|module| &module.module_path);
        all
    }

    /// Each function `name` of each module, in the order of [`Self::all_exported_fn_refs`]. One
    /// module can have two: a function and a method that lowering names so.
    pub(crate) fn exported_fn_refs_of(&self, name: &str) -> Vec<(&str, &ExportedFn)> {
        let owners = self.modules.defining(name).iter();
        let all = owners.flat_map(|(path, at)| {
            let module = self.modules.get(path).into_iter();
            let all = module.flat_map(|m| &m.exported_fns[*at..]);
            all.filter(|f| f.name == name).map(|f| (path.as_str(), f))
        });
        all.collect()
    }

    /// Has a module that is `visible` an `extern "C"` declaration of `name`?
    pub(crate) fn declares_extern(&self, name: &str, visible: impl Fn(&str) -> bool) -> bool {
        let has = |m: &ModuleExports| m.exported_externs.iter().any(|ext| ext.name == name);
        let mut all = self.modules.iter();
        all.any(|(path, module)| has(module) && visible(path))
    }

    /// Has a module of the program a function or a constant without `pub`?
    pub(crate) fn has_unshown(&self) -> bool {
        let has = |m: &ModuleExports| !m.unshown.is_empty() && !m.module_path.starts_with("std.");
        self.modules.values().any(has)
    }

    /// Is the program one file?
    pub(crate) fn stands_alone(&self) -> bool {
        let of_program = |path: &&String| !path.starts_with("std.");
        self.modules.keys().filter(of_program).count() == 1
    }

    /// Has one a function or a constant without `pub` whose name `is` takes?
    pub(crate) fn any_unshown(&self, is: impl Fn(&str) -> bool) -> bool {
        let program = |m: &&ModuleExports| !m.module_path.starts_with("std.");
        let mut all = self.modules.values().filter(program);
        all.any(|m| m.unshown.iter().any(|name| is(name)))
    }

    /// The parameters of each function of the program whose name `is` takes: the module, the
    /// function, the names, and whether it is a method of an `impl`.
    pub(crate) fn parameters<'a>(
        &'a self,
        is: impl Fn(&str) -> bool + 'a,
    ) -> impl Iterator<Item = (&'a str, &'a str, &'a [String], bool)> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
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

/// The last part of a dotted path.
pub(super) fn last_part(path: &str) -> &str {
    path.rsplit('.').next().unwrap_or(path)
}

fn index(map: &Map) -> Index {
    let mut keys: Vec<&String> = map.keys().collect();
    keys.sort();
    let mut index = Index::default();
    for key in keys {
        let ending = last_part(key).to_string();
        index.by_ending.entry(ending).or_default().push(key.clone());
        for name in &map[key].exported {
            let owners = index.by_symbol.entry(name.clone()).or_default();
            if owners.last() != Some(key) {
                owners.push(key.clone());
            }
        }
        for (at, function) in map[key].exported_fns.iter().enumerate() {
            let owners = index.by_name.entry(function.name.clone()).or_default();
            if owners.last().is_none_or(|(last, _)| last != key) {
                owners.push((key.clone(), at));
            }
        }
    }
    index
}

#[cfg(test)]
#[path = "module_table_index_tests.rs"]
mod tests;
