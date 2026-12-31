// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The exported source types of the project, with an index from the bare name of a type to its
//! sources. Both are made from one set and are never changed.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;
use std::sync::Arc;

#[cfg(feature = "std-surface")]
pub(crate) mod two_types;

#[cfg(feature = "std-surface")]
use super::last_part;
use super::{canonical_module, qualifier_matches};
#[cfg(feature = "std-surface")]
use crate::ast::TypeAnn;

#[derive(Clone, Debug, Default)]
pub(crate) struct ExportedTypes {
    all: Arc<BTreeSet<String>>,
    /// `Type` -> each exported `owner.Type`, sorted as `all` is.
    by_name: Arc<BTreeMap<String, Vec<String>>>,
    /// Those without `pub`: a module with no `export` list gives them out too.
    pub(super) private: BTreeSet<String>,
    /// What the files and the types of the program bring, from the first question on.
    #[cfg(feature = "std-surface")]
    graph: std::sync::OnceLock<two_types::Graph>,
}

impl From<BTreeSet<String>> for ExportedTypes {
    fn from(all: BTreeSet<String>) -> Self {
        let mut by_name = BTreeMap::<String, Vec<String>>::new();
        for source in &all {
            if let Some((_, name)) = source.rsplit_once('.') {
                let sources = by_name.entry(name.to_string()).or_default();
                sources.push(source.clone());
            }
        }
        Self {
            all: Arc::new(all),
            by_name: Arc::new(by_name),
            private: BTreeSet::new(),
            #[cfg(feature = "std-surface")]
            graph: std::sync::OnceLock::new(),
        }
    }
}

impl Deref for ExportedTypes {
    type Target = BTreeSet<String>;

    fn deref(&self) -> &Self::Target {
        &self.all
    }
}

impl ExportedTypes {
    /// The exported sources whose bare name is `name`.
    pub(super) fn named(&self, name: &str) -> &[String] {
        self.by_name.get(name).map_or(&[][..], Vec::as_slice)
    }

    /// The last part of each module that exports a type `name`.
    pub(super) fn owner_ends(&self, name: &str) -> Vec<&str> {
        let owners = self.named(name).iter();
        let owners = owners.filter_map(|source| Some(source.rsplit_once('.')?.0));
        owners
            .filter_map(|owner| owner.rsplit('.').next())
            .collect()
    }

    /// The one exported source of `type_name` that `qualifier` gives through `imports`.
    pub(super) fn of_import(
        &self,
        qualifier: &str,
        type_name: &str,
        imports: &[String],
    ) -> Option<String> {
        let named = self.named(type_name);
        if named.is_empty() {
            return None;
        }
        let mut hits = BTreeSet::new();
        for import in imports {
            if !qualifier_matches(qualifier, &canonical_module(import)) {
                continue;
            }
            let terminal = import.rsplit('.').next().unwrap_or(import);
            for source in named {
                let owner = source.rsplit_once('.').map(|(owner, _)| owner);
                if owner.is_some_and(|owner| qualifier_matches(terminal, owner)) {
                    hits.insert(source);
                }
            }
        }
        (hits.len() == 1)
            .then(|| hits.into_iter().next().cloned())
            .flatten()
    }

    /// The exported source that `import` alone gives for the bare `name`: the type of its own
    /// module, else the one type of a module that ends as the import does.
    pub(super) fn given_by(&self, import: &str, name: &str) -> Option<&String> {
        let owned = |source: &String, own: &dyn Fn(&str) -> bool| {
            source.rsplit_once('.').is_some_and(|(owner, _)| own(owner))
        };
        let whole = import == "crate" || import.starts_with("crate.");
        let direct = |owner: &str| {
            if whole {
                owner == import
            } else {
                owner.strip_prefix("crate.") == Some(import)
            }
        };
        let named = self.named(name);
        if let Some(source) = named.iter().find(|source| owned(source, &direct)) {
            return Some(source);
        }
        let terminal = import.rsplit('.').next().unwrap_or(import);
        let near = |owner: &str| qualifier_matches(terminal, owner);
        let mut near = named.iter().filter(|source| owned(source, &near));
        near.next().filter(|_| near.next().is_none())
    }

    /// Can `module.name` be an exported source for some module? A dotted `name` may, whatever
    /// the index says: its last part is the bare name of the source.
    pub(super) fn may_give(&self, name: &str) -> bool {
        name.contains('.') || self.by_name.contains_key(name)
    }
}

#[cfg(feature = "std-surface")]
impl super::Registry {
    /// Do two modules give out a type of one name?
    pub(crate) fn gives_a_name_twice(&self) -> bool {
        let sources = self.exported_types.by_name.values();
        sources.into_iter().any(|sources| sources.len() > 1)
    }

    /// `module.Name` for the record that a literal of the bare `name` with `fields` makes: the last
    /// import whose record has exactly these fields, one without `pub` only where no other has
    /// them. `None` where the bare name says it already, where no record has them, and where two
    /// have them that lie in another way in memory.
    pub(crate) fn literal_owner(
        &self,
        (name, fields): (&str, &[&str]),
        (imports, current): (&[String], Option<&str>),
        records: &BTreeMap<String, (Vec<String>, Vec<TypeAnn>)>,
    ) -> Option<String> {
        let own = |module: &str| self.declared_types.contains(&format!("{module}.{name}"));
        // `use a.T` names the record.
        let is_item = |import: &String| {
            let is_type = |source: &str| self.exported_types.contains(source);
            last_part(import) == name && (is_type(import) || is_type(&canonical_module(import)))
        };
        if current.is_some_and(own) || imports.iter().any(is_item) {
            return None;
        }
        let given = imports.iter();
        let given = given.filter_map(|import| self.exported_types.given_by(import, name));
        let with_record = given.filter_map(|source| {
            let key = self.denotation(source);
            let record = records.get(&key)?;
            let has = |field: &String| fields.contains(&field.as_str());
            let fits = record.0.len() == fields.len() && record.0.iter().all(has);
            fits.then_some((source, key, record))
        });
        let mut fit: Vec<_> = with_record.collect();
        let meant = self.bare_denotations(name, imports);
        if fit.iter().any(|(_, key, _)| meant.contains(key)) {
            fit.retain(|(_, key, _)| meant.contains(key));
        }
        // An alias is no name of a literal, so the module of the record itself is written.
        let (last, _, record) = fit.iter().rfind(|(source, key, _)| *source == key)?;
        // The one that the bare name means needs no word.
        let is_said = meant.len() == 1 && meant.contains(*last);
        let one_layout = fit.iter().all(|(_, _, other)| other == record);
        let spelled = last.strip_prefix("crate.").unwrap_or(last);
        (one_layout && !is_said).then(|| spelled.to_string())
    }
}

#[cfg(test)]
#[path = "exported_tests.rs"]
mod tests;
