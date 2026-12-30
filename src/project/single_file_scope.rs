// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Manifest-bounded module scope for single-file compiler entry points.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::ast::Module;

use super::active_module_table::{ResolvedImportMap, ResolvedImportsGuard};
use super::build_refusals::{parse_cause, parse_entry};
use super::path_deps::{DepRoot, SourceRoots, dep_roots};
use super::sources::module_names::{same_key, second_root};
use super::sources::{canonical_project_root, common_ancestor_dir, resolve_project_entry};
use super::{DEFAULT_TARGET_BLOCK, find_project_root_for_file_checked, load_manifest};
use imports::{local_import_segments, public_import_paths};

/// The one refusal, `E2042`, for a file that imports a local module while no
/// `Mind.toml` governs it. `mindc check`, `mindc test` and `mindc <file>` print
/// it; `mindc build <file>` refuses the same case with the same code.
pub fn missing_project(imports: &[String]) -> String {
    format!(
        "error[type-check][E2042]: local import(s) {} require an enclosing Mind.toml project \
         that declares the source set; add a Mind.toml in the file's directory or a parent",
        imports.join(", ")
    )
}

pub enum Discovery {
    SingleTranslationUnit,
    MissingProject(Vec<String>),
    Project(ProjectScope),
}

/// One immutable source snapshot, parsed under its canonical module path.
#[derive(Clone)]
pub struct CapturedSource {
    path: PathBuf,
    module_path: String,
    source: String,
    module: Module,
}

impl CapturedSource {
    pub fn path(&self) -> &Path {
        &self.path
    }
    pub fn module_path(&self) -> &str {
        &self.module_path
    }
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn module(&self) -> &Module {
        &self.module
    }
}

/// One source of a project as it was read.
#[derive(Clone)]
struct ReadSource {
    path: PathBuf,
    source: String,
    /// `None` when the source does not parse.
    module: Option<Module>,
    /// The parser's own record for this source, captured with the same parse
    /// that produced `module`. Empty when the source did not parse.
    imports: Vec<String>,
}

impl ReadSource {
    fn new(path: &Path, source: String) -> Self {
        let (module, imports) = match crate::parser::parse_with_imports(&source) {
            Ok((module, imports)) => (Some(module), imports),
            Err(_) => (None, Vec::new()),
        };
        Self {
            path: path.to_path_buf(),
            source,
            module,
            imports,
        }
    }
}

pub struct ProjectScope {
    entry: PathBuf,
    /// Entry plus every parseable declared source, in canonical module order.
    /// These modules supply the established implicit whole-project type/enum
    /// metadata surface even when no body import names them.
    sources: Vec<CapturedSource>,
    /// Canonical module paths whose native bodies the entry imports
    /// transitively. The entry itself is always present.
    linked: BTreeSet<String>,
    /// Exact project-discovery result for each importing module and written
    /// import path. This retains the unique-stem resolution performed during
    /// discovery so later consumers never have to reconstruct it by name.
    resolved_imports: ResolvedImportMap,
    table: Box<super::module_table::ModuleTable>,
    enums: Box<crate::ir::GlobalEnums>,
    /// Every module-level `const` of the project, by name, for inlining a
    /// sibling's const at lowering (`ir::set_project_consts`), as the
    /// executable build does.
    consts: std::collections::BTreeMap<String, crate::ast::Node>,
}

impl ProjectScope {
    pub fn entry(&self) -> &Path {
        &self.entry
    }
    pub fn sources(&self) -> &[CapturedSource] {
        &self.sources
    }
    pub fn linked_sources(&self) -> impl Iterator<Item = &CapturedSource> {
        self.sources
            .iter()
            .filter(|source| self.linked.contains(source.module_path()))
    }
    pub fn has_linked_siblings(&self) -> bool {
        self.linked.len() > 1
    }
    /// Project enum registry. The test runner reinstalls it on the worker
    /// before it re-parses the entry, so `Enum.Variant` becomes the same
    /// `Enum::Variant` ident the checker already accepts.
    pub(crate) fn enums(&self) -> &crate::ir::GlobalEnums {
        &self.enums
    }
    /// Resolve a source-level import through the same canonical module table
    /// used by project checking and native compilation.
    pub(crate) fn resolve_import_path(&self, owner: &str, path: &[String]) -> Option<&str> {
        super::call_bindings::resolve_import_target(
            &self.table,
            &self.resolved_imports,
            owner,
            path,
        )
    }
    /// Check a qualified symbol against the exact module selected during
    /// captured project discovery, including that module's export boundary.
    pub(crate) fn resolves_imported_symbol(
        &self,
        owner: &str,
        path: &[String],
        symbol: &str,
    ) -> bool {
        self.resolve_import_path(owner, path)
            .and_then(|target| self.table.get(target))
            .is_some_and(|module| module.exported.iter().any(|name| name == symbol))
    }
    /// Resolve one source function without losing its declaration owner or
    /// conflating ambiguity with absence. This metadata API is not wired into
    /// the legacy checker or lowering paths.
    pub fn resolve_function(
        &self,
        source_owner: &str,
        reference: super::call_bindings::FunctionReference<'_>,
    ) -> super::call_bindings::FunctionResolution {
        let source_module = self
            .sources
            .iter()
            .find(|source| source.module_path() == source_owner)
            .map(CapturedSource::module);
        super::call_bindings::resolve_function(
            &self.table,
            &self.resolved_imports,
            source_owner,
            source_module,
            reference,
        )
    }
    pub fn install(&self) -> ProjectTableGuard {
        let entry_module = self
            .sources
            .first()
            .map(|source| source.module_path().to_string())
            .unwrap_or_else(|| "crate".to_string());
        let mut guard = ProjectTableGuard::install_with_scope(
            (*self.table).clone(),
            (*self.enums).clone(),
            self.resolved_imports.clone(),
            entry_module,
        );
        guard._consts = Some(ConstsGuard::install(&self.consts));
        // `pub import` targets live only on the collision map. This route
        // keeps the scope map for bare-name lookup and unions the collision
        // map in the preflight.
        let parsed = self
            .sources
            .iter()
            .map(|source| (source.module_path().to_string(), source.module().clone()))
            .collect::<Vec<_>>();
        guard._collision_imports = Some(
            super::active_module_table::CollisionImportsGuard::install(link_import_map(&parsed)),
        );
        guard
    }

    /// [`Self::install`] for a route that asks what a call means in the objects of a build
    /// (`link_names::open_for_check`).
    pub(crate) fn install_with_names(&self) -> ProjectTableGuard {
        let linked = self.linked_sources();
        let files = linked.map(|s| (s.module_path().to_string(), s.source()));
        self.install().with_names(&files.collect::<Vec<_>>())
    }
}

thread_local! {
    /// How many [`ConstsGuard`]s are live on this thread.
    static CONSTS_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Seeds the project's cross-module consts for lowering while a scope is
/// installed. A sibling `a.K` reached the flat `--emit-*` and cdylib lowering
/// with no value and panicked ("undefined identifier `K` reached lowering"):
/// only the executable build seeded them. Nested installs of a scope (its
/// siblings' compiles) keep the outermost table; the last guard clears it.
struct ConstsGuard;

impl ConstsGuard {
    fn install(consts: &std::collections::BTreeMap<String, crate::ast::Node>) -> Self {
        if CONSTS_DEPTH.with(|d| d.replace(d.get() + 1)) == 0 {
            crate::ir::set_project_consts(consts.clone());
        }
        ConstsGuard
    }
}

impl Drop for ConstsGuard {
    fn drop(&mut self) {
        if CONSTS_DEPTH.with(|d| d.replace(d.get() - 1)) == 1 {
            crate::ir::clear_project_consts();
        }
    }
}

/// Install the correct table for source bytes already captured by `check`.
pub fn install_for_check(files: &[(PathBuf, String)]) -> Result<ProjectTableGuard> {
    if files.len() == 1 {
        match discover_with_source(&files[0].0, DEFAULT_TARGET_BLOCK, &files[0].1)? {
            Discovery::Project(scope) => return Ok(scope.install_with_names()),
            Discovery::MissingProject(imports) => anyhow::bail!("{}", missing_project(&imports)),
            Discovery::SingleTranslationUnit => {}
        }
    }
    let paths = files
        .iter()
        .map(|(path, _)| path.clone())
        .collect::<Vec<_>>();
    let source_root = common_ancestor_dir(&paths);
    let named = files.iter().map(|(path, source)| {
        let name = folder::module_name(path, &paths, &source_root);
        (name, source.as_str())
    });
    let named: Vec<(String, &str)> = named.collect();
    let parsed = named
        .iter()
        .filter_map(|(name, source)| Some((name.clone(), crate::parser::parse(source).ok()?)))
        .collect();
    Ok(install_parsed(parsed).with_names(&named))
}

/// Gives a file of a check of several `files` its module name while the guard lives. The scope of
/// one file has installed it already.
pub(crate) fn shared_names(
    files: &[(PathBuf, String)],
) -> impl Fn(&Path) -> Option<crate::qualified_enums::ModuleGuard> {
    let paths: Vec<PathBuf> = files.iter().map(|(path, _)| path.clone()).collect();
    let root = (paths.len() > 1).then(|| common_ancestor_dir(&paths));
    move |path| {
        let name = folder::module_name(path, &paths, root.as_ref()?);
        Some(crate::qualified_enums::ModuleGuard::install(name))
    }
}

fn install_parsed(project_modules: Vec<(String, Module)>) -> ProjectTableGuard {
    let mut parsed = crate::project::stdlib::parsed_stdlib_modules_of(&project_modules);
    parsed.extend(project_modules);
    let refs: Vec<(String, &Module)> = parsed
        .iter()
        .map(|(path, module)| (path.clone(), module))
        .collect();
    let enums = super::build_global_enums(&parsed);
    let table = super::module_table::build_module_table(&refs);
    folder::install(table, enums, &parsed)
}

pub struct ProjectTableGuard {
    _guard: super::active_module_table::Guard,
    _enums: Option<crate::qualified_enums::GlobalGuard>,
    _resolved_imports: Option<super::active_module_table::ResolvedImportsGuard>,
    _collision_imports: Option<super::active_module_table::CollisionImportsGuard>,
    _module_path: Option<crate::qualified_enums::ModuleGuard>,
    _consts: Option<ConstsGuard>,
    _names: Option<super::LinkedUnitScope>,
}

impl ProjectTableGuard {
    fn with_names(mut self, files: &[(String, &str)]) -> Self {
        self._names = super::link_names::open_for_check(files);
        self
    }

    pub(crate) fn install(table: super::module_table::ModuleTable) -> Self {
        Self {
            _guard: super::active_module_table::Guard::install_legacy(table),
            _enums: None,
            _resolved_imports: None,
            _collision_imports: None,
            _module_path: None,
            _consts: None,
            _names: None,
        }
    }

    /// Executable compile. Records import targets for the collision preflight
    /// only. The visibility map stays unset, so bare-name lookup is unchanged.
    pub(crate) fn install_executable(
        table: super::module_table::ModuleTable,
        parsed: &[(String, Module)],
    ) -> Self {
        let mut guard = Self::install(table);
        guard._collision_imports = Some(
            super::active_module_table::CollisionImportsGuard::install(link_import_map(parsed)),
        );
        guard
    }

    pub(crate) fn install_with_enums(
        table: super::module_table::ModuleTable,
        enums: crate::ir::GlobalEnums,
    ) -> Self {
        Self {
            _guard: super::active_module_table::Guard::install_legacy(table),
            _enums: Some(crate::qualified_enums::GlobalGuard::install(enums)),
            _resolved_imports: None,
            _collision_imports: None,
            _module_path: None,
            _consts: None,
            _names: None,
        }
    }

    fn install_with_scope(
        table: super::module_table::ModuleTable,
        enums: crate::ir::GlobalEnums,
        resolved_imports: ResolvedImportMap,
        module_path: String,
    ) -> Self {
        Self {
            _guard: super::active_module_table::Guard::install(table),
            _enums: Some(crate::qualified_enums::GlobalGuard::install(enums)),
            _resolved_imports: Some(ResolvedImportsGuard::install(resolved_imports)),
            _collision_imports: None,
            _module_path: Some(crate::qualified_enums::ModuleGuard::install(module_path)),
            _consts: None,
            _names: None,
        }
    }
}

/// Import targets for one executable link. `std` imports stay out, as they do
/// on the shared-library route. A unique file stem resolves when one module owns it.
/// Item paths use the shared module resolver. `pub import` targets are added
/// only to this collision map.
pub(super) fn link_import_map(parsed: &[(String, Module)]) -> ResolvedImportMap {
    let mut modules = BTreeSet::new();
    let mut stems: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut public_imports: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    for (path, module) in parsed {
        if path.starts_with("std.") {
            continue;
        }
        modules.insert(path.clone());
        if let Some(stem) = super::artifact::bare_name(path) {
            stems.entry(stem.into()).or_default().push(path.clone());
        }
        let pubs = public_import_paths(module);
        if !pubs.is_empty() {
            public_imports.insert(path.clone(), pubs);
        }
    }
    let mut resolved = BTreeMap::new();
    for (owner, module) in parsed {
        if owner.starts_with("std.") {
            continue;
        }
        for item in &module.items {
            crate::type_checker::nerve_walk::walk(item, &mut |node| {
                let crate::ast::Node::Import { path, .. } = node else {
                    return;
                };
                let Some(target) = resolve_link_import(path, &modules, &stems) else {
                    return;
                };
                resolved.insert((owner.clone(), path.clone()), target.clone());
                super::artifact::extend_public_import_targets(
                    owner,
                    &target,
                    &public_imports,
                    |path| resolve_link_import(path, &modules, &stems),
                    &mut resolved,
                );
            });
        }
    }
    resolved
}

fn resolve_link_import(
    path: &[String],
    modules: &BTreeSet<String>,
    stems: &BTreeMap<String, Vec<String>>,
) -> Option<String> {
    super::artifact::resolve_import_module(
        path,
        |key| modules.contains(key),
        |stem| {
            stems
                .get(stem)
                .and_then(|found| (found.len() == 1).then(|| found[0].clone()))
        },
    )
}

/// Discover project context without rereading an entry the caller captured.
///
/// A `std.<name>` import that no bundled or builtin module has can only name
/// a module the project supplies (spec/v1.0/stdlib.md, "use `std.<name>`
/// resolution", rule 2), so it selects the project scope too. Without a
/// usable project the entry stays a single translation unit, where the type
/// checker refuses that import (E2002).
pub fn discover_with_source(
    entry: &Path,
    target_block: &str,
    entry_source: &str,
) -> Result<Discovery> {
    let Some(tree) = crate::parser::one_parse::parse(entry_source) else {
        return Ok(Discovery::SingleTranslationUnit);
    };
    let entry_imports = &tree.1;
    let direct = local_import_segments(entry_imports);
    if direct.is_empty() {
        let unknown = imports::all_segments(entry_imports)
            .iter()
            .any(|path| crate::project::stdlib::unknown_std_import(path).is_some());
        let beside = imports::std_beside(entry, entry_imports);
        let scope =
            (unknown || beside).then(|| discover_project(entry, target_block, entry_source, tree));
        return Ok(match scope {
            Some(Ok(Some(scope))) if unknown || scope.has_linked_siblings() => {
                Discovery::Project(scope)
            }
            _ => Discovery::SingleTranslationUnit,
        });
    }
    Ok(
        match discover_project(entry, target_block, entry_source, tree)? {
            Some(scope) => Discovery::Project(scope),
            None => Discovery::MissingProject(direct.iter().map(|path| path.join(".")).collect()),
        },
    )
}

/// The scope of the project governing `entry`, or `None` when none does.
fn discover_project(
    entry: &Path,
    target_block: &str,
    entry_source: &str,
    tree: crate::parser::one_parse::Tree,
) -> Result<Option<ProjectScope>> {
    let (entry_module, entry_imports) = std::rc::Rc::unwrap_or_clone(tree);
    let entry_dir = entry.parent().unwrap_or_else(|| Path::new("."));
    // A temporary manifest is never a project (`build_lock::lock_cwd_project`).
    let Some(project_root) =
        super::build_lock::governing_root(|| find_project_root_for_file_checked(entry_dir))?
    else {
        return Ok(None);
    };
    let project_root = canonical_project_root(&project_root)?;
    let (candidates, source_root, deps) = source_set(
        &project_root,
        target_block,
        Some((entry, entry_imports.as_slice())),
    )?;
    let entry = entry
        .canonicalize()
        .with_context(|| format!("cannot resolve single-file entry {}", entry.display()))?;
    Ok(Some(capture_scope_from_paths(
        &entry,
        entry_source,
        entry_module,
        entry_imports,
        &candidates,
        &SourceRoots::new(&source_root, &deps),
    )?))
}

/// The files that a check of `file` (its path and its imports) reads in the
/// project at `project_root`, with the roots that name their modules. `None`
/// stands for the entry of the manifest.
fn source_set(
    project_root: &Path,
    target_block: &str,
    file: Option<(&Path, &[String])>,
) -> Result<(Vec<PathBuf>, PathBuf, Vec<DepRoot>)> {
    let manifest = load_manifest(project_root)?;
    let selected = manifest
        .targets
        .get(target_block)
        .or_else(|| manifest.targets.get(DEFAULT_TARGET_BLOCK));
    let entry = &manifest.build.entry;
    let joined = project_root.join(entry);
    let (file, imports) = file.unwrap_or((joined.as_path(), &[]));
    let (files, explicit_sources) = super::sources::resolve_sources_for(
        project_root,
        entry,
        selected.and_then(|target| target.sources.as_deref()),
        file,
        imports,
    )?;
    let resolved_entry = resolve_project_entry(project_root, entry)?;
    let source_root = if explicit_sources {
        project_root
    } else {
        resolved_entry.parent().unwrap_or(project_root)
    };
    let deps = dep_roots(project_root).unwrap_or_default();
    Ok((files, source_root.to_path_buf(), deps))
}

pub fn discover(entry: &Path, target_block: &str) -> Result<Discovery> {
    let entry_source = fs::read_to_string(entry)
        .with_context(|| format!("cannot read single-file entry {}", entry.display()))?;
    discover_with_source(entry, target_block, &entry_source)
}

/// Capture a known project source set once for type-check and sibling linking.
pub fn capture_project_scope(
    entry: &Path,
    entry_source: &str,
    candidates: &[PathBuf],
    source_root: &Path,
) -> Result<ProjectScope> {
    let (entry_module, entry_imports) = parse_entry(entry, entry_source)?;
    capture_scope_from_paths(
        entry,
        entry_source,
        entry_module,
        entry_imports,
        candidates,
        &SourceRoots::new(source_root, &[]),
    )
}

fn capture_scope_from_paths(
    entry: &Path,
    entry_source: &str,
    entry_module: Module,
    entry_imports: Vec<String>,
    candidates: &[PathBuf],
    source_root: &SourceRoots<'_>,
) -> Result<ProjectScope> {
    let entry_canonical = entry.canonicalize().unwrap_or_else(|_| entry.to_path_buf());
    let mut captured = Vec::with_capacity(candidates.len());
    for path in candidates {
        if path.canonicalize().unwrap_or_else(|_| path.clone()) == entry_canonical {
            continue;
        }
        let source = fs::read_to_string(path)
            .with_context(|| format!("cannot read declared project source {}", path.display()))?;
        captured.push(ReadSource::new(path, source));
    }
    capture_scope(
        entry,
        entry_source,
        entry_module,
        entry_imports,
        captured,
        source_root,
    )
}

/// Build project scope from source text already captured by the build driver.
#[cfg(feature = "mlir-build")]
pub(crate) fn capture_project_scope_from_texts<'a>(
    entry: &Path,
    entry_source: &str,
    candidates: impl IntoIterator<Item = (&'a Path, &'a str)>,
    source_root: &Path,
) -> Result<ProjectScope> {
    let (entry_module, entry_imports) = parse_entry(entry, entry_source)?;
    let others = candidates.into_iter().filter(|(path, _)| *path != entry);
    capture_scope(
        entry,
        entry_source,
        entry_module,
        entry_imports,
        others.map(|(path, source)| ReadSource::new(path, source.to_string())),
        &SourceRoots::new(source_root, &[]),
    )
}

fn capture_scope(
    entry: &Path,
    entry_source: &str,
    entry_module: Module,
    entry_imports: Vec<String>,
    candidates: impl IntoIterator<Item = ReadSource>,
    source_root: &SourceRoots<'_>,
) -> Result<ProjectScope> {
    let entry_canonical = entry.canonicalize().unwrap_or_else(|_| entry.to_path_buf());
    let entry_module_path = source_root.key(entry);
    let mut by_path = BTreeMap::<String, ReadSource>::new();
    let mut stems = BTreeMap::<String, Vec<String>>::new();
    for candidate in candidates {
        let path = &candidate.path;
        if path.canonicalize().unwrap_or_else(|_| path.clone()) == entry_canonical {
            continue;
        }
        let mut module_path = source_root.key(path);
        let first = by_path.get(&module_path).map(|first| first.path.as_path());
        if let Some(first) = first.or((module_path == entry_module_path).then_some(entry)) {
            let second = second_root(&module_path, first, path);
            module_path = second.ok_or_else(|| same_key(&module_path, first, path))?;
        }
        let named = super::artifact::bare_name(&module_path).and(path.file_stem());
        if let Some(stem) = named.and_then(|value| value.to_str()) {
            let key = module_path.clone();
            stems.entry(stem.to_string()).or_default().push(key);
        }
        by_path.insert(module_path, candidate);
    }
    imports::own_stem(&mut stems, entry, &entry_module_path);

    let mut pending = BTreeSet::new();
    let mut resolved_imports = BTreeMap::new();
    for path in imports::all_segments(&entry_imports) {
        // No file imports itself: the path of the entry is no answer to its own import.
        let found = imports::resolve(&path, &by_path, "", &stems);
        // An entry import that reaches only the entry names nothing: it stays unused.
        if let Some(key) = found.filter(|key| *key != entry_module_path) {
            pending.insert(key.clone());
            resolved_imports.insert((entry_module_path.clone(), path), key);
        }
    }
    let mut linked = BTreeSet::from([entry_module_path.clone()]);
    while let Some(key) = pending.pop_first() {
        if linked.contains(&key) {
            continue;
        }
        let Some(candidate) = by_path.get(&key) else {
            continue;
        };
        let path = candidate.path.display();
        let parsed = candidate.module.is_some();
        let cause = || parse_cause(&candidate.source);
        anyhow::ensure!(parsed, "imported sibling {path} does not parse{}", cause());
        for path in imports::all_segments(&candidate.imports) {
            let dep = imports::resolve(&path, &by_path, &entry_module_path, &stems);
            if let Some(dep) = dep {
                if !linked.contains(&dep) {
                    pending.insert(dep);
                }
            }
        }
        linked.insert(key);
    }

    for (owner, candidate) in &by_path {
        if candidate.module.is_some() {
            for path in imports::all_segments(&candidate.imports) {
                let entry = &entry_module_path;
                if let Some(target) = imports::resolve(&path, &by_path, entry, &stems) {
                    resolved_imports.insert((owner.clone(), path), target);
                }
            }
        }
    }

    imports::pass_on_public_imports(
        (&entry_module_path, &entry_module),
        &by_path,
        &stems,
        &mut resolved_imports,
    );

    let mut sources = vec![CapturedSource {
        path: entry.to_path_buf(),
        module_path: entry_module_path,
        source: entry_source.to_string(),
        module: entry_module,
    }];
    sources.extend(by_path.into_iter().filter_map(|(module_path, candidate)| {
        candidate.module.map(|module| CapturedSource {
            path: candidate.path,
            module_path,
            source: candidate.source,
            module,
        })
    }));
    let files = sources.iter().map(|s| (s.module_path.clone(), &s.module));
    let files: Vec<(String, &Module)> = files.collect();
    let mut parsed = crate::project::stdlib::parsed_stdlib_modules_of(&files);
    parsed.extend(
        sources
            .iter()
            .map(|source| (source.module_path.clone(), source.module.clone())),
    );
    let refs = parsed
        .iter()
        .map(|(path, module)| (path.clone(), module))
        .collect::<Vec<_>>();
    let table = super::module_table::build_module_table(&refs);
    // Cross-module const values for lowering. A name two modules define with
    // different values is left out of the table (`build_project_consts`), so
    // lowering never inlines the wrong owner's value; owner-qualified
    // references (`left.VALUE`) still check and evaluate.
    let (consts, _) = super::build_project_consts(&table, Some(&resolved_imports), &parsed);
    // Build qualified type visibility with the same owner bindings used by
    // native linking; raw basenames are insufficient for a root-level entry.
    let _resolved_guard =
        super::active_module_table::ResolvedImportsGuard::install(resolved_imports.clone());
    let mut enums = super::build_global_enums(&parsed);
    // A check or a test of the entry decides string comparisons over the
    // program it links, with this table also where it is not installed
    // (`string_equality::project`).
    enums.string_project = crate::eval::string_equality::ProjectModules::of_program(
        &parsed,
        &linked,
        table.clone(),
        resolved_imports.clone(),
    );
    Ok(ProjectScope {
        entry: entry.to_path_buf(),
        sources,
        linked,
        resolved_imports,
        table: Box::new(table),
        enums: Box::new(enums),
        consts,
    })
}

pub mod dependents;
mod folder;
mod imports;
pub mod linked;
pub mod world_reach;

#[cfg(test)]
mod tests;
