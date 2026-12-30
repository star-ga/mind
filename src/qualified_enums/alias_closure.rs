// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Closure of an exported type alias over owner-qualified alias targets.

use std::collections::{BTreeMap, BTreeSet};

use super::{canonical_module, last_part, qualifier_matches};
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::type_aliases::full_names;
use crate::project::one_read::Tree;

/// `owner.T` for each type parameter of a function of each module.
fn type_params<M: Tree>(parsed: &[(String, M)]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for (owner, module) in parsed {
        let module: &Module = module.borrow();
        let mut pending: Vec<&Node> = module.items.iter().collect();
        while let Some(item) = pending.pop() {
            match item {
                Node::Block { stmts, .. } => pending.extend(stmts),
                Node::ImplBlock { methods, .. } => pending.extend(methods),
                Node::FnDef(def, _) => {
                    found.extend(def.type_params.iter().map(|t| format!("{owner}.{t}")));
                }
                _ => {}
            }
        }
    }
    found
}

/// `owner.T` for each struct, enum and alias without `pub` of a module that has no `export` list.
fn private_types<M: Tree>(parsed: &[(String, M)]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for (owner, module) in parsed {
        let module: &Module = module.borrow();
        let (mut listed, mut of_module) = (false, Vec::new());
        let mut pending: Vec<&Node> = module.items.iter().collect();
        while let Some(item) = pending.pop() {
            match item {
                Node::Block { stmts, .. } => pending.extend(stmts),
                Node::Export { .. } => listed = true,
                Node::StructDef { name, is_pub, .. } | Node::EnumDef { name, is_pub, .. }
                    if !is_pub =>
                {
                    of_module.push(format!("{owner}.{name}"));
                }
                Node::TypeAlias { name, .. } if !module.spelling.is_pub(item) => {
                    of_module.push(format!("{owner}.{name}"));
                }
                _ => {}
            }
        }
        if !listed {
            found.extend(of_module);
        }
    }
    found
}

/// `owner.T` for each name of a type parameter in `params` and of an alias in `aliases`, both
/// `module.name`, that the module `owner` writes as a type where it is no type parameter: it
/// means the alias there. A project without such a pair of names is not walked.
fn written_types<'a, M: Tree>(
    parsed: &[(String, M)],
    params: &BTreeSet<String>,
    aliases: impl Iterator<Item = &'a String>,
) -> BTreeSet<String> {
    let bare = |key: &String| key.rsplit('.').next().unwrap_or(key).to_string();
    let aliases: BTreeSet<String> = aliases.map(bare).collect();
    let names: BTreeSet<String> = params.iter().map(bare).collect();
    let names: BTreeSet<String> = names.intersection(&aliases).cloned().collect();
    let mut found = BTreeSet::new();
    if !names.is_empty() {
        for (owner, module) in parsed {
            let module: &Module = module.borrow();
            let written = crate::eval::type_names::written_types(&module.items, &names);
            found.extend(written.iter().map(|name| format!("{owner}.{name}")));
        }
    }
    found
}

/// Does the module that is read now write `name` as a type where it is no type parameter?
pub(crate) fn writes_type(name: &str) -> bool {
    let written = |module: String| {
        let key = format!("{module}.{name}");
        crate::ir::with_global_enums(|global| global.qualified.written_types.contains(&key))
    };
    super::current_module_path().is_some_and(written)
}

/// Does another file than the one that is read now have a type or a type parameter `name`?
pub(crate) fn is_far_type(name: &str) -> bool {
    let here = super::current_module_path();
    let far = |key: &String| {
        let split = key.rsplit_once('.');
        split.is_some_and(|(owner, last)| last == name && here.as_deref() != Some(owner))
    };
    crate::ir::with_global_enums(|global| {
        let all = &global.qualified;
        all.type_params.iter().any(far) || all.declared_types.iter().any(far)
    })
}

/// The result of each C function of `owner`, under a key that no constant has: the test run
/// calls it from a module that does not hold the declaration.
pub(super) fn foreign_results<'a>(
    owner: &'a str,
    fns: &'a [crate::ast::ExternFn],
    aliases: &'a crate::eval::type_aliases::LocalTypeAliases,
) -> impl Iterator<Item = (String, TypeAnn)> + 'a {
    fns.iter().filter_map(move |function| {
        let ret = aliases.resolve(function.ret_type.as_ref()?);
        Some((format!("{owner}.{}()", function.name), ret))
    })
}

pub(super) fn resolve_qualified_alias_target(
    target: &TypeAnn,
    owner: &str,
    raw: &BTreeMap<String, TypeAnn>,
    imports: &BTreeMap<String, Vec<String>>,
    exported: &BTreeSet<String>,
    resolving: &mut BTreeSet<String>,
) -> Option<TypeAnn> {
    let TypeAnn::Named(name) = target else {
        return Some(target.clone());
    };
    let Some((qualifier, alias_name)) = name.rsplit_once('.') else {
        return Some(target.clone());
    };
    let mut owners = BTreeSet::new();
    if qualifier_matches(qualifier, owner) {
        owners.insert(owner.to_string());
    }
    for import in imports.get(owner).into_iter().flatten() {
        let imported_owner = canonical_module(import);
        if qualifier_matches(qualifier, &imported_owner) {
            owners.insert(imported_owner);
        }
    }
    let resolved_owner = (owners.len() == 1)
        .then(|| owners.into_iter().next())
        .flatten()?;
    let source_key = format!("{resolved_owner}.{alias_name}");
    if resolved_owner != owner && !exported.contains(&source_key) {
        return Some(target.clone());
    }
    let nested = raw.get(&source_key)?;
    if !resolving.insert(source_key.clone()) {
        return None;
    }
    let result =
        resolve_qualified_alias_target(nested, &resolved_owner, raw, imports, exported, resolving);
    resolving.remove(&source_key);
    result
}

impl super::Registry {
    /// Note the type parameters of the functions of `parsed`, after the aliases.
    pub(super) fn note_type_params<M: Tree>(&mut self, parsed: &[(String, M)]) {
        self.type_params = type_params(parsed);
        let names = self
            .type_params
            .iter()
            .map(|key| last_part(key).to_string());
        self.param_names = names.collect();
        self.exported_types.private = private_types(parsed);
        self.written_types = written_types(parsed, &self.type_params, self.alias_written.keys());
    }

    /// Is `source` a struct, an enum or an alias without `pub`?
    pub(crate) fn is_private(&self, source: &str) -> bool {
        self.exported_types.private.contains(source)
    }

    /// Has a module of the program a struct, an enum or an alias without `pub`?
    pub(crate) fn has_private(&self) -> bool {
        let of_program = |source: &String| !source.starts_with("std.");
        self.exported_types.private.iter().any(of_program)
    }

    /// The module that declares the type `name`, where it is the only one of the project.
    pub(crate) fn lone_owner(&self, name: &str) -> Option<String> {
        match self.exported_types.named(name) {
            [source] => Some(source.rsplit_once('.')?.0.to_string()),
            _ => None,
        }
    }

    pub(crate) fn is_declared(&self, source: &str) -> bool {
        self.declared_types.contains(source)
    }

    /// Does the module of `source` keep this type to itself (an export list without it)?
    #[cfg(feature = "std-surface")]
    pub(crate) fn hides(&self, source: &str) -> bool {
        !self.exported_types.contains(source) || self.exported_types.private.contains(source)
    }

    /// The target of an imported alias written by its bare name: `Byte` for `pub type
    /// Byte = u8` of an imported module. A declaration of the writing module wins, and a
    /// name that two imports give stays as written. One that an import passes on (`pub import`)
    /// stands behind what the imports declare themselves.
    pub(super) fn bare_alias_source(
        &self,
        name: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<String> {
        let own = current.map(|module| format!("{module}.{name}"));
        if own.is_some_and(|own| self.declared_types.contains(&own) && !full_names::has(&own)) {
            return None;
        }
        if self.is_type_param(name, current, imports) {
            return None;
        }
        let denoted = self.bare_denotations(name, imports);
        match denoted.first() {
            None => Some(self.denotation(&self.passed_alias(name, imports)?)),
            Some(source) if denoted.len() == 1 => Some(source.clone()),
            _ => None,
        }
    }

    /// The target of the alias `source` for the module `reader`. A name in it is one of the module
    /// that declares the alias: where the program has several structs of that name (`layouts`), the
    /// reader gets the full name, `crate.lb.S`. An alias of a struct of another module, `lb.S`, is
    /// that struct.
    pub(super) fn target_for(
        &self,
        source: &str,
        reader: Option<&str>,
        layouts: &BTreeSet<String>,
    ) -> Option<TypeAnn> {
        let target = self.alias_targets.get(source);
        if layouts.is_empty() && target.is_some() {
            return target.cloned();
        }
        let end = self.behind_alias(source);
        let (owner, bare) = end.rsplit_once('.')?;
        let full = |key: &str| {
            let (of, bare) = key.rsplit_once('.')?;
            let several = layouts.contains(key) && !key.starts_with("std.");
            let name = if reader == Some(of) { bare } else { key };
            several.then(|| TypeAnn::Named(name.to_string()))
        };
        if let Some(meant) = full(&end) {
            return Some(meant);
        }
        let Some(target) = self.alias_targets.get(&end).or(target) else {
            let declared = end != source && self.is_declared(&end);
            return declared.then(|| TypeAnn::Named(bare.to_string()));
        };
        Some(crate::eval::type_aliases::each_name(
            target.clone(),
            &|name| full(&self.behind_alias(&self.meaning_of(name, owner)?)),
        ))
    }

    /// Is `name` a type parameter of a function of the module `scope`, or of one that it
    /// imports, whose signature is read there? A type parameter is a declaration too, but only
    /// inside its function: a module that writes the name elsewhere means the alias.
    pub(super) fn is_type_param(
        &self,
        name: &str,
        scope: Option<&str>,
        imports: &[String],
    ) -> bool {
        if !self.param_names.contains(last_part(name))
            || scope.is_some_and(|module| self.written_types.contains(&format!("{module}.{name}")))
        {
            return false;
        }
        let imported = imports.iter().map(|import| canonical_module(import));
        let mut scopes = scope.map(str::to_string).into_iter().chain(imported);
        scopes.any(|module| self.type_params.contains(&format!("{module}.{name}")))
    }

    /// Distinct types the bare `name` denotes through `imports`. Each import
    /// counts through its direct key or, failing that, the terminal-segment
    /// fallback. An alias that re-exports a type denotes that type, so two
    /// imports that name one type are one name, not an ambiguity.
    pub(super) fn bare_denotations(&self, name: &str, imports: &[String]) -> BTreeSet<String> {
        let meant = self.meant_sources(name, imports);
        meant.iter().map(|source| self.denotation(source)).collect()
    }

    /// The exported sources that the bare `name` can mean through `imports`.
    pub(super) fn meant_sources(&self, name: &str, imports: &[String]) -> BTreeSet<String> {
        if !self.exported_types.may_give(name) {
            return BTreeSet::new();
        }
        // `use r.Name` names the type itself, before each module that has one of this name.
        let is_named = |import: &&String| import.ends_with(name) && last_part(import) == name;
        let named = imports.iter().filter(is_named);
        let named = named.flat_map(|import| [canonical_module(import), import.clone()]);
        let named: BTreeSet<String> = named
            .filter(|source| self.exported_types.contains(source))
            .collect();
        if !named.is_empty() {
            return named;
        }
        // A program has many imports, and few modules have a type of this name: an import that does
        // not end as one of them gives none.
        let dotted = name.contains('.');
        let ends = self.exported_types.owner_ends(name);
        let near = |import: &&String| dotted || ends.iter().any(|end| import.ends_with(end));
        let given = imports.iter().filter(near).filter_map(|import| {
            if dotted {
                let direct = format!("{}.{name}", canonical_module(import));
                return self.exported_types.contains(&direct).then_some(direct);
            }
            self.exported_types.given_by(import, name).cloned()
        });
        let mut given: BTreeSet<String> = given.collect();
        // A type without `pub` hides none that another import gives out.
        if given
            .iter()
            .any(|source| !self.exported_types.private.contains(source))
        {
            given.retain(|source| !self.exported_types.private.contains(source));
        }
        given
    }

    /// What the declared `owner.Name` denotes: an enum its collision-safe key,
    /// an alias the declared type its target names in the alias owner's scope,
    /// any other type itself. An alias whose target names no declared type
    /// (a scalar, a tensor, an unresolved or cyclic name) denotes itself, so it
    /// still counts as its own owner, as before.
    pub(super) fn denotation(&self, source: &str) -> String {
        let mut seen = BTreeSet::new();
        let mut current = source.to_string();
        loop {
            if let Some(key) = self.type_keys.get(&current) {
                return key.clone();
            }
            let Some(target) = self.alias_written.get(&current) else {
                return current;
            };
            if !seen.insert(current.clone()) {
                return current;
            }
            let TypeAnn::Named(name) = target else {
                return current;
            };
            let owner = current.rsplit_once('.').map_or("", |(owner, _)| owner);
            let local = format!("{owner}.{name}");
            let next = if local != current && self.declared_types.contains(&local) {
                Some(local)
            } else if self.is_canonical_type(name) {
                // The parser already rewrote a qualified enum target to its key.
                return name.clone();
            } else if name.contains('.') {
                let imports = self
                    .module_imports
                    .get(owner)
                    .map_or(&[][..], Vec::as_slice);
                self.type_source_in(name, imports, Some(owner))
            } else {
                None
            };
            match next {
                Some(next) => current = next,
                None => return current,
            }
        }
    }
}

impl super::Registry {
    /// Enum names a bare key could not name alone: one module declares the
    /// enum, and another declared type of that name (a struct, or an alias of
    /// a different type) exists. Such an enum takes its owner-qualified key,
    /// so a module-qualified spelling never resolves to a bare key that a bare
    /// spelling would read as ambiguous. Reads `self` with the bare keys
    /// installed provisionally; `rebuild` installs the final keys afterwards.
    pub(super) fn shadowed_enum_names<T>(
        &mut self,
        by_name: &BTreeMap<String, Vec<(String, T)>>,
    ) -> BTreeSet<String> {
        for (name, owners) in by_name {
            if let [(owner, _)] = owners.as_slice() {
                self.type_keys
                    .insert(format!("{owner}.{name}"), name.clone());
            }
        }
        let shadowed = self
            .declared_types
            .iter()
            .filter_map(|source| {
                let (_, name) = source.rsplit_once('.')?;
                let bare_enum = by_name.get(name).is_some_and(|owners| owners.len() == 1);
                (bare_enum
                    && !self.type_keys.contains_key(source)
                    && self.denotation(source) != name)
                    .then(|| name.to_string())
            })
            .collect();
        self.type_keys.clear();
        shadowed
    }
}

impl super::ParseScope {
    /// Has a module of the project a type alias?
    pub(crate) fn has_alias(&self) -> bool {
        !self.registry.alias_names.is_empty()
    }

    /// The struct or the enum that `name`, an alias of an imported module, stands for in the file
    /// that is parsed, as a path of that file names it. `None` for every other name, and for an
    /// alias of a type that has no literal, such as a number.
    pub(crate) fn imported_alias(&self, name: &str, imports: &[String]) -> Option<String> {
        let registry = &self.registry;
        if !registry.alias_names.contains(last_part(name)) {
            return None;
        }
        let current = self.current.as_deref();
        let source = registry.declared_source(name, current, imports)?;
        let owner = source.rsplit_once('.').map(|(owner, _)| owner);
        // An alias of the file itself is known to the parser.
        if owner == current || !registry.alias_written.contains_key(&source) {
            return None;
        }
        let meant = registry.denotation(&source);
        if meant == source {
            return None;
        }
        match meant.rsplit_once('.') {
            // `crate.b::E` is the key of an enum and no name of the module `crate`.
            Some((owner, bare)) if current == Some(owner) && !meant.contains("::") => {
                Some(bare.to_string())
            }
            _ => Some(meant),
        }
    }
}
