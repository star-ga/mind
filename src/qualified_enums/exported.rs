// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The exported source types of the project, with an index from the bare name of a type to its
//! sources. Both are made from one set and are never changed.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Deref;
use std::sync::Arc;

use super::{canonical_module, qualifier_matches};

#[derive(Clone, Debug, Default)]
pub(crate) struct ExportedTypes {
    all: Arc<BTreeSet<String>>,
    /// `Type` -> each exported `owner.Type`, sorted as `all` is.
    by_name: Arc<BTreeMap<String, Vec<String>>>,
    /// Those without `pub`: a module with no `export` list gives them out too.
    pub(super) private: BTreeSet<String>,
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

#[cfg(test)]
#[path = "exported_tests.rs"]
mod tests;
