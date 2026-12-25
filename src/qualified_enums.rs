// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Owner-preserving enum metadata for manifest projects.
//!
//! Canonical metadata includes private declarations because their defining
//! module still has to lower functions that return them. Source lookup is a
//! separate operation: it receives the current module and its imports, and
//! exposes another module's enum only when that enum is exported.

#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
use std::collections::BTreeMap;
#[cfg(feature = "cross-module-imports")]
use std::collections::BTreeSet;

#[cfg(feature = "cross-module-imports")]
use crate::{ast::TypeAnn, eval::int_types::Numbers};

#[cfg(feature = "cross-module-imports")]
mod alias_closure;
#[cfg(feature = "cross-module-imports")]
mod built_in_names;
#[cfg(feature = "cross-module-imports")]
mod canonical_types;
#[cfg(feature = "cross-module-imports")]
mod exported;
#[cfg(feature = "cross-module-imports")]
mod table_entries;
#[cfg(feature = "cross-module-imports")]
mod variant_problem;
#[cfg(feature = "cross-module-imports")]
use alias_closure::resolve_qualified_alias_target;
#[cfg(feature = "cross-module-imports")]
pub(crate) use alias_closure::writes_type;
#[cfg(feature = "cross-module-imports")]
pub(crate) use canonical_types::{
    canonical_type_from, canonical_type_here, const_type_entries, declared_behind,
    declaring_module, each_const_type, enum_here, hidden_number_in, import_named,
    imported_const_declared_types, type_of_owner,
};
#[cfg(feature = "cross-module-imports")]
pub(crate) use variant_problem::BareVariantProblem;

#[cfg(feature = "cross-module-imports")]
#[derive(Clone, Debug, Default)]
pub(crate) struct Registry {
    /// `crate.path.Enum` -> collision-safe internal enum key.
    type_keys: BTreeMap<String, String>,
    /// Canonical source keys for every declared enum, struct, and alias.
    declared_types: BTreeSet<String>,
    /// Canonical source type keys that may be named outside their owner.
    exported_types: exported::ExportedTypes,
    /// Canonical source alias key -> target resolved within that source owner.
    alias_targets: BTreeMap<String, TypeAnn>,
    /// Canonical source alias key -> target as its owner wrote it, read by `denotation`.
    alias_written: BTreeMap<String, TypeAnn>,
    /// The last part of each key of `alias_written`: any other name is no alias.
    alias_names: BTreeSet<String>,
    /// Module path -> its resolved import paths, for reading a type in its owner's scope.
    pub(crate) module_imports: BTreeMap<String, Vec<String>>,
    /// `owner.NAME` -> the declared type of that module-level constant; `owner.f()` -> the
    /// result of a C function that `owner` declares.
    const_types: BTreeMap<String, TypeAnn>,
    /// `owner.T` for each type parameter of a function of the module.
    type_params: BTreeSet<String>,
    /// The last part of each key of `type_params`: any other name is no type parameter.
    param_names: BTreeSet<String>,
    /// `owner.T` where the module writes such a name as a type outside of its function.
    written_types: BTreeSet<String>,
    /// `owner.Result` or `owner.Option` where the module writes the built-in one (`built_in_names`).
    built_in_sums: BTreeSet<String>,
    pub(crate) variant_tags: BTreeMap<String, i64>,
    pub(crate) payload_types: BTreeMap<String, Vec<TypeAnn>>,
    pub(crate) slots: BTreeMap<String, usize>,
    pub(crate) boxed: BTreeSet<String>,
    pub(crate) struct_field_names: BTreeMap<String, Vec<String>>,
    pub(crate) numbers: Numbers,
}

#[cfg(feature = "cross-module-imports")]
impl Registry {
    fn owner_for(
        &self,
        qualifier: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<String> {
        let mut owners = BTreeSet::new();
        if let Some(module) = current {
            if qualifier_matches(qualifier, module) {
                owners.insert(module.to_string());
            }
        }
        for import in imports {
            let canonical = canonical_module(import);
            if qualifier_matches(qualifier, &canonical) {
                owners.insert(canonical);
            }
        }
        (owners.len() == 1)
            .then(|| owners.into_iter().next())
            .flatten()
    }

    fn resolve_type_in(
        &self,
        spelling: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<String> {
        let (qualifier, enum_name) = spelling.rsplit_once('.')?;
        if let Some(owner) = self.owner_for(qualifier, imports, current) {
            let source_key = format!("{owner}.{enum_name}");
            if current == Some(owner.as_str()) || self.exported_types.contains(&source_key) {
                if let Some(key) = self.type_keys.get(&source_key) {
                    return Some(key.clone());
                }
            }
        }
        // `canonical_module("config")` is `crate.config`. A sources list that
        // names `src/config.mind` records the owner as `crate.src.config`.
        // The qualifier still names that owner. One exported match resolves.
        // Two matches stay unresolved.
        let source = self.imported_exported_source(qualifier, enum_name, imports)?;
        self.type_keys.get(&source).cloned()
    }

    /// Exported `owner.Type` named by `qualifier` through one of `imports`.
    ///
    /// The direct `crate.<import>.Type` key wins. Otherwise the import's last
    /// segment must match the registered owner's last segment, and exactly
    /// one exported type may match.
    fn imported_exported_source(
        &self,
        qualifier: &str,
        type_name: &str,
        imports: &[String],
    ) -> Option<String> {
        self.exported_types.of_import(qualifier, type_name, imports)
    }

    pub(crate) fn resolve_variant_in(
        &self,
        spelling: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<String> {
        let (type_spelling, variant) = spelling
            .rsplit_once("::")
            .or_else(|| spelling.rsplit_once('.'))?;
        let enum_key = if is_bare_name(type_spelling) {
            // A bare head (`Table::RawResponses`) written outside the enum's
            // module names an IMPORTED enum whose registry key is owner-qualified
            // because another module declares the same enum name. Left bare, the
            // spelling misses the registry and lowering finds no tag for it. A
            // type the current module declares keeps lexical precedence and its
            // historical spelling (lowering resolves that one against the current
            // module); a non-colliding key equals the bare head and is unchanged.
            let current = current?;
            if self
                .declared_types
                .contains(&format!("{current}.{type_spelling}"))
            {
                return None;
            }
            match self.imported_enum_key(type_spelling, imports) {
                Ok(Some(key)) if key != type_spelling => key,
                _ => return None,
            }
        } else {
            self.resolve_type_in(type_spelling, imports, current)?
        };
        let key = format!("{enum_key}::{variant}");
        self.variant_tags.contains_key(&key).then_some(key)
    }

    /// Resolve a bare type name through the importing module's imports alone:
    /// `Ok(Some(key))` when every import that exports it denotes one enum,
    /// `Ok(None)` when they denote one non-enum type, and `Err(types)` with
    /// the number of distinct denoted types (0, or 2 and more) otherwise.
    /// `bare_visible` and `bare_type_is_ambiguous` count the same
    /// `bare_denotations`, so all three agree on ambiguity.
    pub(crate) fn imported_enum_key(
        &self,
        name: &str,
        imports: &[String],
    ) -> Result<Option<String>, usize> {
        let denoted = self.bare_denotations(name, imports);
        match denoted.first() {
            Some(key) if denoted.len() == 1 => Ok(self.is_canonical_type(key).then(|| key.clone())),
            _ => Err(denoted.len()),
        }
    }

    /// The number of payload parts of `variant` of the enum `head`: a bare name as `imports` give
    /// it, or the key that the parser wrote for a qualified path. `None` for a name that gives no
    /// variant and for a variant with field names.
    #[cfg(feature = "std-surface")]
    pub(crate) fn payload_parts(
        &self,
        head: &str,
        variant: &str,
        imports: &[String],
    ) -> Option<usize> {
        let owner = if is_bare_name(head) {
            self.imported_enum_key(head, imports).ok()??
        } else {
            head.to_string()
        };
        self.parts_of(&format!("{owner}::{variant}"))
    }

    /// Each variant of an imported enum, by its bare name, with its number of payload parts.
    #[cfg(feature = "std-surface")]
    pub(crate) fn bare_payload_parts(&self, imports: &[String]) -> Vec<(String, usize)> {
        let visible = self.visible_enum_keys(imports, None);
        let keys = self.variant_tags.keys();
        keys.filter_map(|key| {
            let (owner, variant) = key.rsplit_once("::")?;
            let parts = self.parts_of(key).filter(|_| visible.contains(owner))?;
            Some((variant.to_string(), parts))
        })
        .collect()
    }

    #[cfg(feature = "std-surface")]
    fn parts_of(&self, key: &str) -> Option<usize> {
        let known =
            self.variant_tags.contains_key(key) && !self.struct_field_names.contains_key(key);
        known.then(|| self.payload_types.get(key).map_or(0, Vec::len))
    }

    fn bare_visible(&self, name: &str, imports: &[String], current: Option<&str>) -> bool {
        // A declaration in the current module has lexical precedence over
        // imported owners with the same bare spelling.
        current.is_some_and(|module| self.type_keys.contains_key(&format!("{module}.{name}")))
            || self.bare_denotations(name, imports).len() == 1
    }

    pub(crate) fn bare_type_is_ambiguous(
        &self,
        name: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> bool {
        !current.is_some_and(|module| self.type_keys.contains_key(&format!("{module}.{name}")))
            && self.bare_denotations(name, imports).len() > 1
    }

    pub(crate) fn is_canonical_type(&self, name: &str) -> bool {
        self.type_keys.values().any(|key| key == name)
    }

    /// One owner rule for every qualified type: the sources-list owner
    /// (`crate.src.defs`) resolves here exactly as it does in `type_source_in`.
    pub(crate) fn source_type_is_visible(
        &self,
        spelling: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> bool {
        self.type_source_in(spelling, imports, current)
            .is_some_and(|source| self.declared_types.contains(&source))
    }

    /// `owner.Name` for a visible qualified type spelling `qualifier.Name`,
    /// with the sources-list owner rule of `resolve_type_in` (`crate.src.defs`).
    fn type_source_in(
        &self,
        spelling: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<String> {
        let (qualifier, name) = spelling.rsplit_once('.')?;
        if let Some(owner) = self.owner_for(qualifier, imports, current) {
            let source_key = format!("{owner}.{name}");
            if current == Some(owner.as_str()) || self.exported_types.contains(&source_key) {
                return Some(source_key);
            }
        }
        self.imported_exported_source(qualifier, name, imports)
    }

    fn resolve_alias_in(
        &self,
        spelling: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> Option<TypeAnn> {
        if !self.alias_names.contains(last_part(spelling)) {
            return None;
        }
        if is_bare_name(spelling) {
            return self.bare_alias_target(spelling, imports, current);
        }
        let source = self.type_source_in(spelling, imports, current)?;
        self.alias_targets.get(&source).cloned()
    }

    pub(crate) fn is_canonical_variant(&self, name: &str) -> bool {
        self.variant_tags.contains_key(name)
    }

    pub(crate) fn tag(&self, key: &str) -> Option<i64> {
        self.variant_tags.get(key).copied()
    }

    pub(crate) fn bare_variant_is_visible(
        &self,
        variant: &str,
        imports: &[String],
        current: Option<&str>,
    ) -> bool {
        self.visible_enum_keys(imports, current)
            .iter()
            .any(|key| self.variant_tags.contains_key(&format!("{key}::{variant}")))
    }

    pub(crate) fn has_bare_variant(&self, variant: &str) -> bool {
        self.variant_tags.keys().any(|key| {
            key.rsplit_once("::")
                .is_some_and(|(_, name)| name == variant)
        })
    }

    pub(crate) fn visible_enum_keys(
        &self,
        imports: &[String],
        current: Option<&str>,
    ) -> BTreeSet<String> {
        self.type_keys
            .iter()
            .filter(|(source, _)| {
                let (owner, _) = source.rsplit_once('.').unwrap();
                current == Some(owner)
                    || (self.exported_types.contains(*source)
                        && imports
                            .iter()
                            .any(|path| built_in_names::gives(path, source)))
            })
            .map(|(_, key)| key.clone())
            .collect()
    }

    #[cfg(feature = "std-surface")]
    pub(crate) fn install_ir_metadata(
        &self,
        ir: &mut crate::ir::IRModule,
        module: &crate::ast::Module,
    ) {
        let imports = module_imports(module);
        let visible = self.visible_enum_keys(&imports, current_module_path().as_deref());
        for (key, tag) in &self.variant_tags {
            if key
                .rsplit_once("::")
                .is_some_and(|(owner, _)| visible.contains(owner))
            {
                ir.enum_variant_tags.insert(key.clone(), *tag);
            }
        }
        for (key, payload) in &self.payload_types {
            if key
                .rsplit_once("::")
                .is_some_and(|(owner, _)| visible.contains(owner))
            {
                ir.enum_payload_types.insert(key.clone(), payload.clone());
            }
        }
        for key in &visible {
            if let Some(slots) = self.slots.get(key) {
                ir.enum_payload_slots.insert(key.clone(), *slots);
            }
            if self.boxed.contains(key) {
                ir.boxed_enums.insert(key.clone());
            }
        }
        for (key, fields) in &self.struct_field_names {
            if key
                .rsplit_once("::")
                .is_some_and(|(owner, _)| visible.contains(owner))
            {
                ir.enum_struct_field_names
                    .insert(key.clone(), fields.clone());
            }
        }
    }
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn module_imports(module: &crate::ast::Module) -> Vec<String> {
    let owner = current_module_path();
    let mut imports = Vec::new();
    let mut pending: Vec<&crate::ast::Node> = module.items.iter().rev().collect();
    while let Some(item) = pending.pop() {
        match item {
            // `module name { use x ... }` is a transparent Block: its imports are the file's.
            crate::ast::Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
            crate::ast::Node::Import { path, .. } => imports.push(
                crate::project::active_module_table::resolve_import(owner.as_deref(), path)
                    .unwrap_or_else(|| path.join(".")),
            ),
            _ => {}
        }
    }
    imports
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn resolve_alias_target(name: &str, imports: &[String]) -> Option<TypeAnn> {
    let current = current_module_path();
    crate::ir::with_global_enums(|global| {
        global
            .qualified
            .resolve_alias_in(name, imports, current.as_deref())
    })
}

/// A single identifier segment: no module qualifier and no `::` path.
#[cfg(feature = "cross-module-imports")]
fn is_bare_name(name: &str) -> bool {
    !name.is_empty() && !name.contains('.') && !name.contains("::")
}

/// `Name` of `owner.Name`, and a bare name itself.
#[cfg(feature = "cross-module-imports")]
fn last_part(key: &str) -> &str {
    key.rsplit_once('.').map_or(key, |(_, name)| name)
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn canonical_module(path: &str) -> String {
    if path == "crate" || path.starts_with("crate.") {
        path.to_string()
    } else {
        format!("crate.{path}")
    }
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn qualifier_matches(qualifier: &str, canonical: &str) -> bool {
    qualifier == canonical
        || canonical
            .strip_prefix("crate.")
            .is_some_and(|short| qualifier == short)
        || canonical
            .rsplit_once('.')
            .is_some_and(|(_, terminal)| qualifier == terminal)
}

#[derive(Clone, Default)]
pub(crate) struct ParseScope {
    names: Vec<String>,
    #[cfg(feature = "cross-module-imports")]
    registry: std::sync::Arc<Registry>,
    #[cfg(feature = "cross-module-imports")]
    current: Option<String>,
}

impl ParseScope {
    pub(crate) fn capture() -> Self {
        crate::ir::with_global_enums(|g| Self {
            names: g.names.clone(),
            #[cfg(feature = "cross-module-imports")]
            registry: g.qualified.clone(),
            #[cfg(feature = "cross-module-imports")]
            current: current_module_path(),
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.names.is_empty()
    }

    pub(crate) fn is_enum_name(&self, name: &str, imports: &[String]) -> bool {
        if !self.names.iter().any(|known| known == name) {
            return false;
        }
        #[cfg(feature = "cross-module-imports")]
        return self.registry.type_keys.is_empty()
            || self
                .registry
                .bare_visible(name, imports, self.current.as_deref());
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = imports;
            true
        }
    }

    pub(crate) fn resolve_type(&self, name: &str, imports: &[String]) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        return self
            .registry
            .resolve_type_in(name, imports, self.current.as_deref());
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = (name, imports);
            None
        }
    }

    /// `Enum::Variant` when `variant` is a unit variant of `enum_name`.
    /// The key is the bare registry key. A colliding enum name is left
    /// unresolved here; the qualified resolver owns that case.
    pub(crate) fn unit_variant_key(&self, enum_name: &str, variant: &str) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        {
            // Only a project enum name. A field access on any other ident
            // stays a field access.
            if !self.names.iter().any(|known| known == enum_name) {
                return None;
            }
            let key = format!("{enum_name}::{variant}");
            self.registry.variant_tags.contains_key(&key).then_some(key)
        }
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = (enum_name, variant);
            None
        }
    }

    /// Add the variants that the project declares, for the parser's `unit_variants` pass: the
    /// number of values and the field names. A variant of this file stays as it is.
    pub(crate) fn add_variants(
        &self,
        shapes: &mut std::collections::BTreeMap<String, (usize, Vec<String>)>,
    ) {
        #[cfg(feature = "cross-module-imports")]
        for key in self.registry.variant_tags.keys() {
            let values = self.registry.payload_types.get(key).map_or(0, Vec::len);
            let names = self.registry.struct_field_names.get(key);
            shapes
                .entry(key.clone())
                .or_insert_with(|| (values, names.cloned().unwrap_or_default()));
        }
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = shapes;
    }

    pub(crate) fn resolve_variant(&self, name: &str, imports: &[String]) -> Option<String> {
        #[cfg(feature = "cross-module-imports")]
        return self
            .registry
            .resolve_variant_in(name, imports, self.current.as_deref());
        #[cfg(not(feature = "cross-module-imports"))]
        {
            let _ = (name, imports);
            None
        }
    }
}

#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
thread_local! {
    static CURRENT_MODULE: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "cross-module-imports")]
pub(crate) struct ModuleGuard(Option<String>);

#[cfg(feature = "cross-module-imports")]
impl ModuleGuard {
    pub(crate) fn install(path: impl Into<String>) -> Self {
        Self(CURRENT_MODULE.with(|cell| cell.borrow_mut().replace(path.into())))
    }
}

#[cfg(feature = "cross-module-imports")]
impl Drop for ModuleGuard {
    fn drop(&mut self) {
        CURRENT_MODULE.with(|cell| *cell.borrow_mut() = self.0.take());
    }
}

#[cfg(feature = "cross-module-imports")]
pub(crate) struct GlobalGuard(crate::ir::GlobalEnums);

#[cfg(feature = "cross-module-imports")]
impl GlobalGuard {
    pub(crate) fn install(enums: crate::ir::GlobalEnums) -> Self {
        let previous = crate::ir::with_global_enums(Clone::clone);
        crate::ir::set_global_enums(enums);
        Self(previous)
    }
}

#[cfg(feature = "cross-module-imports")]
impl Drop for GlobalGuard {
    fn drop(&mut self) {
        crate::ir::set_global_enums(std::mem::take(&mut self.0));
    }
}

#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
pub(crate) fn current_module_path() -> Option<String> {
    CURRENT_MODULE.with(|cell| cell.borrow().clone())
}

/// The registry key of enum `name` of module `owner`; `None` when `owner` declares no such enum.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
pub(crate) fn enum_key(owner: &str, name: &str) -> Option<String> {
    let source = format!("{owner}.{name}");
    crate::ir::with_global_enums(|g| g.qualified.type_keys.get(&source).cloned())
}

#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
pub(crate) fn current_enum_key(name: &str) -> String {
    current_module_path()
        .and_then(|module| enum_key(&module, name))
        .unwrap_or_else(|| name.to_string())
}

#[cfg(feature = "std-surface")]
pub(crate) fn local_variant_key(name: &str, tags: &BTreeMap<String, i64>) -> Option<String> {
    if tags.contains_key(name) {
        return Some(name.to_string());
    }
    let key = format!("{}::{name}", current_module_path()?);
    tags.contains_key(&key).then_some(key)
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn rebuild(parsed: &[(String, crate::ast::Module)], enums: &mut crate::ir::GlobalEnums) {
    use crate::project::module_table::{collect_module_enums, collect_module_exports};

    type Decl = (String, crate::project::module_table::ExportedEnum);
    let mut by_name: BTreeMap<String, Vec<Decl>> = BTreeMap::new();
    let mut exported = BTreeSet::new();
    let mut declared = BTreeSet::new();
    let mut raw_alias_targets = BTreeMap::new();
    let mut alias_imports = BTreeMap::new();
    let mut const_types = BTreeMap::new();
    for (path, module) in parsed {
        let _module_guard = ModuleGuard::install(path.clone());
        let exports = collect_module_exports(path, module);
        let aliases = crate::eval::type_aliases::LocalTypeAliases::new(&module.items);
        alias_imports.insert(path.clone(), module_imports(module));
        let mut explicit_exports = false;
        let mut pending: Vec<&crate::ast::Node> = module.items.iter().rev().collect();
        while let Some(item) = pending.pop() {
            match item {
                crate::ast::Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
                crate::ast::Node::Export { .. } => explicit_exports = true,
                _ => {}
            }
        }
        let mut pending: Vec<&crate::ast::Node> = module.items.iter().rev().collect();
        while let Some(item) = pending.pop() {
            match item {
                crate::ast::Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
                crate::ast::Node::TypeAlias { name, target, .. } => {
                    let source_key = format!("{path}.{name}");
                    raw_alias_targets.insert(source_key.clone(), aliases.resolve(target));
                    declared.insert(source_key.clone());
                    if !explicit_exports || exports.exported.iter().any(|item| item == name) {
                        exported.insert(source_key);
                    }
                }
                crate::ast::Node::ExternBlock { fns, .. } => {
                    const_types.extend(alias_closure::foreign_results(path, fns, &aliases));
                }
                crate::ast::Node::EnumDef { name, .. }
                | crate::ast::Node::StructDef { name, .. } => {
                    let source_key = format!("{path}.{name}");
                    declared.insert(source_key.clone());
                    if !explicit_exports || exports.exported.iter().any(|item| item == name) {
                        exported.insert(source_key);
                    }
                }
                _ => {}
            }
        }
        const_types.extend(table_entries::of(path, module, &aliases));
        for decl in collect_module_enums(module) {
            by_name
                .entry(decl.name.clone())
                .or_default()
                .push((path.clone(), decl));
        }
    }
    for owners in by_name.values_mut() {
        owners.sort_by(|(a, _), (b, _)| a.cmp(b));
    }
    let alias_targets = raw_alias_targets
        .iter()
        .filter_map(|(source_key, target)| {
            let owner = source_key.rsplit_once('.')?.0;
            let resolved = resolve_qualified_alias_target(
                target,
                owner,
                &raw_alias_targets,
                &alias_imports,
                &exported,
                &mut BTreeSet::new(),
            )?;
            Some((source_key.clone(), resolved))
        })
        .collect();

    enums.names.clear();
    enums.variant_tags.clear();
    enums.payload_types.clear();
    enums.slots.clear();
    enums.boxed.clear();
    enums.struct_field_names.clear();
    let mut registry = Registry {
        declared_types: declared,
        exported_types: exported.into(),
        alias_targets,
        ..Registry::default()
    };
    let bare = raw_alias_targets.keys().map(|key| last_part(key));
    registry.alias_names = bare.map(str::to_string).collect();
    registry.alias_written = raw_alias_targets;
    registry.module_imports = alias_imports;
    registry.const_types = const_types;
    registry.note_type_params(parsed);

    let shadowed = registry.shadowed_enum_names(&by_name);
    for (enum_name, owners) in by_name {
        enums.names.push(enum_name.clone());
        let collision = owners.len() > 1;
        // An enum with the name of a built-in one is no built-in one for the files that import it.
        let built_in = matches!(enum_name.as_str(), "Option" | "Result");
        let owner_keyed = collision || built_in || shadowed.contains(&enum_name);
        for (owner_index, (module_path, decl)) in owners.into_iter().enumerate() {
            let enum_key = if owner_keyed {
                format!("{module_path}::{enum_name}")
            } else {
                enum_name.clone()
            };
            registry
                .type_keys
                .insert(format!("{module_path}.{enum_name}"), enum_key.clone());
            let tag_base = if collision {
                ((owner_index as i64) + 1) << 32
            } else {
                0
            };
            let mut tags = (tag_base..).zip(&decl.variants);
            let numbered = tags.any(|(tag, variant)| variant.number != tag)
                && decl.variants.iter().all(|v| v.payload.is_empty());
            for (tag, variant) in (tag_base..).zip(&decl.variants) {
                let key = format!("{enum_key}::{}", variant.name);
                registry.variant_tags.insert(key.clone(), tag);
                if numbered {
                    registry.numbers.insert(key.clone(), (tag, variant.number));
                }
                if !variant.payload.is_empty() {
                    let payload = variant.payload.clone();
                    registry.payload_types.insert(key.clone(), payload);
                }
                if !variant.field_names.is_empty() {
                    let names = variant.field_names.clone();
                    registry.struct_field_names.insert(key.clone(), names);
                }
            }
            let arities = decl.variants.iter().map(|variant| variant.payload.len());
            let max_arity = arities.max().unwrap_or(0);
            if max_arity > 0 {
                registry.slots.insert(enum_key.clone(), 1 + max_arity);
                registry.boxed.insert(enum_key.clone());
            }
        }
    }
    registry.note_built_in_sums(parsed);
    enums.qualified = registry.into();
    enums.names.sort();
    enums.names.dedup();
    canonical_types::resolve_owner_types(parsed, enums);
}
