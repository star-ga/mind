// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a bare type name means in a module: a struct, an enum or an alias, which the module
//! declares, imports, or gets from an import that passes it on (`pub import`).

use std::collections::{BTreeMap, BTreeSet};

use super::super::{Registry, canonical_module, current_module_path, last_part};
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::int_types::Numbers;
use crate::project::active_module_table::import_paths;

/// The path of each import of `module` that `counts` takes, in the order of the file; `counts` is
/// asked whether the line is a `pub import`.
fn imports_that(module: &Module, counts: fn(bool) -> bool) -> Vec<String> {
    let owner = current_module_path();
    let mut imports = Vec::new();
    let mut pending: Vec<&Node> = module.items.iter().rev().collect();
    while let Some(item) = pending.pop() {
        match item {
            // `module name { use x ... }` is a transparent Block: its imports are the file's.
            Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
            Node::Import { path, public, .. } if counts(*public) => {
                imports.extend(import_paths(owner.as_deref(), path));
            }
            _ => {}
        }
    }
    imports
}

pub(crate) fn module_imports(module: &Module) -> Vec<String> {
    imports_that(module, |_| true)
}

/// The imports that `module` gives on to each file that imports it.
pub(crate) fn passed_on(module: &Module) -> Vec<String> {
    imports_that(module, |public| public)
}

/// What a cast gives of a value whose type has a name of several types, and nobody can tell which.
pub(crate) enum CastOf {
    /// The number of its variant, or the number that it is itself.
    Number,
    /// One of the types is a record, so the value may be an address.
    Address,
    /// No number is right for each type: two enums give two numbers to one tag, or a number of
    /// another type is such a tag.
    Several,
}

/// What the types of one name are that the program can hold a value of.
pub(crate) struct Kinds {
    /// One is a record, whose value is an address that a program may calculate with.
    record: bool,
    /// One is an enum without values.
    plain: bool,
    /// Each enum without values runs as its written numbers: no tag of a variant is another number.
    placed: bool,
    /// One is an enum with values.
    boxed: bool,
    /// One is a whole number or a `bool`.
    integer: bool,
    /// No tag stands for two numbers.
    one: bool,
    /// How many are enums.
    enums: usize,
}

impl Kinds {
    /// Can a value be an enum value that runs as another number than the written one, or an address
    /// of an enum with values, and no address of a record?
    pub(crate) fn is_no_number(&self) -> bool {
        !self.record && (self.boxed || !self.placed)
    }

    /// Can a value be the address of a struct?
    pub(crate) fn is_record(&self) -> bool {
        self.record
    }

    /// Is it one enum without values, beside a text, which is never stored there, or a number that
    /// each variant runs as?
    pub(crate) fn is_one_enum(&self) -> bool {
        self.plain && self.enums == 1 && !self.record && (self.placed || !self.integer)
    }

    /// Has no value an operator? A plain enum has none, unless the name can be a number too: each
    /// value is that number then.
    pub(crate) fn has_no_operator(&self) -> bool {
        self.is_no_number() || (!self.record && self.plain && !self.integer)
    }
}

impl Registry {
    /// The source key of the type that the bare `name` is in module `scope`, outside of the
    /// functions that have a type parameter of that name. `use lib.Name` gives it too.
    pub(crate) fn meaning_of(&self, name: &str, scope: &str) -> Option<String> {
        let imports = self.imports_of(scope);
        let source = self.declared_source(name, Some(scope), imports);
        let source = source.or_else(|| self.imported_source(name, imports));
        let source = source.or_else(|| imports.iter().find_map(|import| self.item(import, name)));
        source.or_else(|| self.passed_source(name, imports))
    }

    /// The type `name` that `use lib.Name` names itself.
    fn item(&self, import: &str, name: &str) -> Option<String> {
        let source = canonical_module(import);
        (last_part(import) == name && self.declared_types.contains(&source)).then_some(source)
    }

    /// [`Self::passed_source`] where it is an alias.
    pub(in super::super) fn passed_alias(&self, name: &str, imports: &[String]) -> Option<String> {
        let source = self.passed_source(name, imports)?;
        self.alias_written.contains_key(&source).then_some(source)
    }

    /// The one type `name` that a module of `imports`, which declares none itself, passes on from
    /// the modules of its `pub import` lines, however far.
    fn passed_source(&self, name: &str, imports: &[String]) -> Option<String> {
        if self.passed_on.is_empty() {
            return None;
        }
        let (mut seen, mut found) = (BTreeSet::new(), BTreeSet::new());
        let mut pending: Vec<&String> = imports.iter().collect();
        while let Some(import) = pending.pop() {
            if !seen.insert(import) {
                continue;
            }
            let given = self.exported_types.given_by(import, name).cloned();
            match given.or_else(|| self.item(import, name)) {
                Some(source) => drop(found.insert(source)),
                None => pending.extend(
                    self.passed_on
                        .get(&canonical_module(import))
                        .into_iter()
                        .flatten(),
                ),
            }
        }
        found.pop_first().filter(|_| found.is_empty())
    }

    /// The type that the declared `source` stands for: itself, or the struct or the enum at the end
    /// of its chain of aliases. An alias of any other type stands for itself.
    pub(crate) fn behind_alias(&self, source: &str) -> String {
        let mut seen = BTreeSet::new();
        let mut current = source.to_string();
        while let Some(TypeAnn::Named(name)) = self.alias_written.get(&current) {
            let owner = current.rsplit_once('.').map_or("", |(owner, _)| owner);
            let next = self
                .meaning_of(name, owner)
                .filter(|_| seen.insert(current.clone()));
            let Some(next) = next else { break };
            current = next;
        }
        current
    }

    /// The source key of each enum and each alias of the program, none of std.
    pub(crate) fn enums_and_aliases(&self) -> impl Iterator<Item = &String> {
        let all = self.alias_written.keys().chain(self.type_keys.keys());
        all.filter(|key| !key.starts_with("std."))
    }

    /// Is `end` (see [`Self::behind_alias`]) an alias of a number?
    pub(crate) fn stands_for_number(&self, end: &str) -> bool {
        let number = crate::project::module_table::foreign_aliases::is_scalar;
        self.alias_targets.get(end).is_some_and(number)
    }

    /// The type that the enum or the alias `source` stands for: an alias of a number its number.
    pub(crate) fn enum_or_target(&self, source: &str) -> TypeAnn {
        let end = self.behind_alias(source);
        let target = self.alias_targets.get(&end).cloned();
        target.unwrap_or(TypeAnn::Named(end))
    }

    /// What each type with the bare `name` that the program can hold stands for, as
    /// [`Self::behind_alias`] gives it.
    fn called(&self, name: &str) -> BTreeSet<String> {
        let held = |source: &&String| {
            last_part(source) == name && (!source.starts_with("std.") || self.reaches_std(source))
        };
        let sources = self.declared_types.iter().filter(held);
        sources.map(|source| self.behind_alias(source)).collect()
    }

    /// The numbers of each enum that is called `name` in some module, by itself or by an alias.
    pub(super) fn numbers_called(&self, name: &str) -> Numbers {
        let ends = self.called(name);
        let keys: Vec<&String> = ends.iter().filter_map(|e| self.type_keys.get(e)).collect();
        let mut found = self.numbers.clone();
        found.retain(|path, _| {
            let owner = path.rsplit_once("::").map(|(owner, _)| owner);
            keys.iter().any(|key| Some(key.as_str()) == owner)
        });
        found
    }

    /// What the types called `name` are. A text, a list and a float are refused where a value of one
    /// is stored, so they do not count.
    pub(crate) fn kinds_of(&self, name: &str) -> Kinds {
        let (mut numbers, mut one) = (BTreeMap::new(), true);
        let (mut record, mut boxed, mut integer) = (false, false, false);
        let mut enums = 0;
        for end in self.called(name) {
            enums += usize::from(self.type_keys.contains_key(&end));
            match (self.type_keys.get(&end), self.alias_targets.get(&end)) {
                (Some(key), _) if self.boxed.contains(key) => boxed = true,
                (Some(key), _) => {
                    let head = format!("{key}::");
                    let tags = self.variant_tags.range(head.clone()..);
                    for (path, tag) in tags.take_while(|(path, _)| path.starts_with(&head)) {
                        let number = self.numbers.get(path).map_or(*tag, |(_, number)| *number);
                        one &= *numbers.entry(*tag).or_insert(number) == number;
                    }
                }
                (None, Some(target)) => integer |= is_integer(target),
                (None, None) => record = true,
            }
        }
        let plain = !numbers.is_empty();
        let placed = numbers.iter().all(|(tag, number)| tag == number);
        Kinds {
            record,
            plain,
            placed,
            boxed,
            integer,
            one,
            enums,
        }
    }

    /// What a cast gives of a value whose type is called `name`.
    pub(crate) fn cast_of(&self, name: &str) -> CastOf {
        let kinds = self.kinds_of(name);
        match kinds.one && (kinds.placed || !kinds.integer) {
            false => CastOf::Several,
            true if kinds.record || kinds.boxed => CastOf::Address,
            true => CastOf::Number,
        }
    }
}

/// Is a value of `ty` a whole number or a `bool`, which stands where an enum is without a refusal?
fn is_integer(ty: &TypeAnn) -> bool {
    let named = ["i8", "i16", "u8", "u16", "u64", "usize", "isize"];
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => named.contains(&name.as_str()),
        _ => false,
    }
}
