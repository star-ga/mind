// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Scoped ownership of the active cross-module export table.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use super::module_table::ModuleTable;

mod bare_scope;
mod bare_select;
pub(crate) mod owned_consts;
pub(crate) mod qualified;
#[cfg(feature = "std-surface")]
pub(crate) use qualified::withheld;
pub(crate) use qualified::{
    QualifiedFn, exports, import_paths, lookup_qualified_fn, qualified_owner, taken_word,
    two_modules,
};

pub(crate) type ResolvedImportMap = BTreeMap<(String, Vec<String>), String>;
type QualifiedImportMap = BTreeMap<(String, usize, usize, String, bool), String>;

thread_local! {
    static ACTIVE: RefCell<Option<ModuleTable>> = const { RefCell::new(None) };
    /// Legacy whole-project checks intentionally expose the supplied files as
    /// one translation unit. Per-call table checks must remain import-scoped.
    static LEGACY_VISIBLE_SCOPE: Cell<bool> = const { Cell::new(false) };
    /// Import spellings resolved during manifest-bounded source capture.
    /// Keys include the importing owner so a unique basename cannot leak
    /// across modules or override an exact qualified path.
    static ACTIVE_RESOLVED_IMPORTS: RefCell<Option<ResolvedImportMap>> =
        const { RefCell::new(None) };
    /// Import targets for the executable collision preflight only.
    /// The executable compiler does not install the visibility import map:
    /// that map also narrows bare-name lookup. This record does not.
    static COLLISION_IMPORTS: RefCell<Option<ResolvedImportMap>> = const { RefCell::new(None) };
    /// Evaluator parsing keeps the owner qualifier for namespace references,
    /// while the ordinary AST intentionally folds `mod.name` to `name`.
    /// Keep those references span-scoped during evaluator setup so qualified
    /// access can be admitted without making an ambiguous bare name visible.
    static ACTIVE_QUALIFIED_IMPORTS: RefCell<Option<QualifiedImportMap>> =
        const { RefCell::new(None) };
}

/// Replace the active table. Retained for project-build compatibility.
pub(crate) fn set(table: Option<ModuleTable>) {
    ACTIVE.with(|cell| *cell.borrow_mut() = table);
}

/// Borrow the active table for one non-reentrant lookup.
pub(crate) fn with<R>(f: impl FnOnce(Option<&ModuleTable>) -> R) -> R {
    ACTIVE.with(|cell| f(cell.borrow().as_ref()))
}

pub(crate) fn legacy_visible_scope() -> bool {
    LEGACY_VISIBLE_SCOPE.with(Cell::get)
}

/// Resolve an import through captured project bindings, falling back to the
/// ordinary exact module-table lookup when no captured binding exists.
pub(crate) fn resolve_import(owner: Option<&str>, path: &[String]) -> Option<String> {
    let captured = |cell: &RefCell<Option<ResolvedImportMap>>| {
        let key = (owner?.to_string(), path.to_vec());
        cell.borrow().as_ref()?.get(&key).cloned()
    };
    // An executable build has its targets here, and the entry for a path that names nothing.
    let recorded = || {
        COLLISION_IMPORTS
            .with(captured)
            .filter(|target| target != "crate")
    };
    let target = ACTIVE_RESOLVED_IMPORTS.with(captured).or_else(recorded);
    target.or_else(|| with(|table| Some(table?.get_import(path)?.module_path.clone())))
}

/// Return the exact project modules selected by imports captured for `owner`.
/// `Some(empty)` means the owner was captured but has no local imports; `None`
/// means this is a legacy table installation without captured project scope.
fn captured_import_targets_from_map(
    map: Option<&ResolvedImportMap>,
    owner: Option<&str>,
) -> Option<BTreeSet<String>> {
    let owner = owner?;
    Some(
        map?.range((owner.to_string(), Vec::new())..)
            .take_while(|((importer, _), _)| importer == owner)
            .map(|(_, target)| target.clone())
            .collect(),
    )
}

/// `std.posix` publishes libc names (`open`, `close`, `umask`, …). Those
/// names are visible only to a file that imports `std.posix` (or to
/// `std.posix` itself). Every other file keeps the pre-posix resolution:
/// its own `extern "C"` declaration is the callee.
const IMPORT_SCOPED_MODULE: &str = "std.posix";

type AdmittedStd = (BTreeSet<String>, BTreeSet<String>);

thread_local! {
    /// `std` modules that the file currently being checked imports by
    /// path. Independent of the captured import map: std imports are dropped
    /// from that map because the seed blob satisfies them. The second set has
    /// also those that they give on.
    static ADMITTED_IMPORTS: RefCell<AdmittedStd> =
        const { RefCell::new((BTreeSet::new(), BTreeSet::new())) };
    /// `extern "C"` names declared in the file currently being checked.
    /// They hide a same-named import-scoped export for the whole check, so
    /// the call stays on the extern lowering path.
    static LOCAL_EXTERN_NAMES: RefCell<BTreeSet<String>> = const { RefCell::new(BTreeSet::new()) };
    static QUALIFIED_POSIX_CALLS: RefCell<BTreeSet<(usize, usize)>> = const { RefCell::new(BTreeSet::new()) };
    /// Import path of each desugared `qualifier.name` call, keyed by span.
    /// With the written word and member, to choose among the paths that the word holds.
    static QUALIFIED_CALL_IMPORTS: RefCell<BTreeMap<(usize, usize), qualified::Written>> =
        const { RefCell::new(BTreeMap::new()) };
}

pub(crate) fn is_import_scoped_module(module: &str) -> bool {
    module == IMPORT_SCOPED_MODULE
}

fn admitted_import(module: &str) -> bool {
    ADMITTED_IMPORTS.with(|cell| cell.borrow().0.contains(module))
}

/// Does the file under check import the std module `module`, or one that gives it on?
pub(crate) fn std_in_sight(module: &str) -> bool {
    ADMITTED_IMPORTS.with(|cell| cell.borrow().1.contains(module))
}

fn local_extern_hides(name: &str) -> bool {
    LOCAL_EXTERN_NAMES.with(|cell| cell.borrow().contains(name))
}

/// Whether `module`'s bare exports may satisfy a lookup in `owner`.
/// Import-scoped modules are excluded from the legacy whole-table set
/// unless this file imported them, the captured map names them, or the
/// file being checked is that module.
fn bare_module_visible(
    module: &str,
    owner: Option<&str>,
    captured: &Option<BTreeSet<String>>,
) -> bool {
    if is_import_scoped_module(module) {
        return owner == Some(module)
            || captured
                .as_ref()
                .is_some_and(|targets| targets.contains(module))
            || admitted_import(module);
    }
    captured
        .as_ref()
        .is_none_or(|targets| targets.contains(module))
}

fn collect_file_scope(
    items: &[crate::ast::Node],
    admitted: &mut BTreeSet<String>,
    externs: &mut BTreeSet<String>,
    qualifiers: &mut BTreeMap<String, BTreeSet<String>>,
) {
    for item in items {
        match item {
            crate::ast::Node::Import { path, alias, .. } => {
                let joined = path.join(".");
                qualifiers
                    .entry(joined.clone())
                    .or_default()
                    .insert(joined.clone());
                for qualifier in path.last().into_iter().chain(alias.iter()) {
                    qualifiers
                        .entry(qualifier.clone())
                        .or_default()
                        .insert(joined.clone());
                }
                if path.first().is_some_and(|root| root == "std") {
                    admitted.insert(joined);
                }
            }
            crate::ast::Node::ExternBlock { fns, .. } => {
                for function in fns {
                    externs.insert(function.name.clone());
                }
            }
            crate::ast::Node::Block { stmts, .. } => {
                collect_file_scope(stmts, admitted, externs, qualifiers);
            }
            _ => {}
        }
    }
}

/// Installs the file-local import admission and extern-name set for one
/// check or lower, and restores the previous sets on drop.
pub(crate) struct FileScopeGuard {
    previous_admitted: AdmittedStd,
    previous_externs: BTreeSet<String>,
    previous_qualified: BTreeSet<(usize, usize)>,
    previous_calls: BTreeMap<(usize, usize), qualified::Written>,
}

impl FileScopeGuard {
    pub(crate) fn install(module: &crate::ast::Module) -> Self {
        let mut admitted = BTreeSet::new();
        let mut externs = BTreeSet::new();
        let mut qualifiers = BTreeMap::new();
        collect_file_scope(&module.items, &mut admitted, &mut externs, &mut qualifiers);
        // The parser folds a qualified call to its bare member. Retain its
        // recorded qualifier so a same-named local extern hides only bare calls.
        let qualified = module
            .spelling
            .call_qualifiers
            .iter()
            .filter_map(|(span, qualifier)| {
                let targets = qualifiers.get(&qualifier.replace("::", "."))?;
                (targets.len() == 1 && targets.contains(IMPORT_SCOPED_MODULE))
                    .then_some((span.start(), span.end()))
            })
            .collect();
        let previous_qualified = QUALIFIED_POSIX_CALLS.with(|cell| cell.replace(qualified));
        let qualified_calls = module
            .spelling
            .call_qualifiers
            .iter()
            .map(|(span, qualifier)| {
                let word = qualifier.replace("::", ".");
                let written = (word, String::new(), Default::default());
                ((span.start(), span.end()), written)
            })
            .collect();
        let qualified_calls = qualified::with_members(qualified_calls, module);
        let previous_calls = QUALIFIED_CALL_IMPORTS.with(|cell| cell.replace(qualified_calls));
        let given = crate::project::stdlib::given_on::with_given(admitted.iter().cloned());
        let previous_admitted = ADMITTED_IMPORTS.with(|cell| cell.replace((admitted, given)));
        let previous_externs = LOCAL_EXTERN_NAMES.with(|cell| cell.replace(externs));
        Self {
            previous_admitted,
            previous_externs,
            previous_qualified,
            previous_calls,
        }
    }
}

impl Drop for FileScopeGuard {
    fn drop(&mut self) {
        QUALIFIED_POSIX_CALLS.with(|cell| {
            *cell.borrow_mut() = std::mem::take(&mut self.previous_qualified);
        });
        ADMITTED_IMPORTS.with(|cell| {
            *cell.borrow_mut() = std::mem::take(&mut self.previous_admitted);
        });
        LOCAL_EXTERN_NAMES.with(|cell| {
            *cell.borrow_mut() = std::mem::take(&mut self.previous_externs);
        });
        QUALIFIED_CALL_IMPORTS.with(|cell| {
            *cell.borrow_mut() = std::mem::take(&mut self.previous_calls);
        });
    }
}

/// The defining module and signature of a bare name visible to `owner`.
/// A local `extern "C"` hides the name. The current module's own export
/// wins over an import. The flag is `false` when several modules export the
/// same signature (explicit multi-file checking): the module is then the
/// first visible one, and no single declaring scope applies.
fn resolve_visible(
    owner: Option<&str>,
    name: &str,
) -> Option<(String, bool, super::module_table::ExportedFn)> {
    if local_extern_hides(name) {
        return None;
    }
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let table = table.as_ref()?;
            let mut candidates = table.exported_fn_candidate_refs(name);
            let imports = resolved.borrow();
            bare_select::drop_private(table, owner, name, imports.as_ref(), &mut candidates);
            if let Some(owner) = owner {
                if let Some((module, function)) =
                    candidates.iter().find(|(module, _)| *module == owner)
                {
                    return Some(((*module).to_string(), true, (*function).clone()));
                }
            }
            let selected = bare_scope::functions(table, &candidates, owner, &captured);
            let mut selected = selected.iter();
            let first = selected.next()?;
            if selected.next().is_some() {
                // Explicit multi-file checking historically exposed one
                // translation-unit namespace. Preserve that scope only when
                // every duplicate carries the exact same ABI; manifest
                // captures and conflicting signatures remain fail-closed.
                if captured.is_some() || candidates.iter().any(|(_, function)| *function != first.1)
                {
                    return None;
                }
                return Some((first.0.to_string(), false, first.1.clone()));
            }
            Some((first.0.to_string(), true, first.1.clone()))
        })
    })
}

/// Linker symbol for a call or definition that resolved to `std.posix`.
/// The source name stays `close`; the object symbol is `mind_posix_close`
/// so it cannot interpose libc when the same program also has
/// `extern "C" { fn close... }`.
pub(crate) fn link_name(owner: Option<&str>, name: &str) -> String {
    match resolve_visible(owner, name) {
        Some((module, _, _)) if is_import_scoped_module(&module) && !kept_own(owner, name) => {
            format!("mind_posix_{name}")
        }
        _ => name.to_string(),
    }
}

/// A function that an `export { .. }` list of the project file `owner` leaves out is no candidate
/// of `resolve_visible`, but it is the file's own: its definition and its bare calls keep the name,
/// else it takes the link name of `std.posix` and answers the calls that mean std.
fn kept_own(owner: Option<&str>, name: &str) -> bool {
    let project = owner.filter(|path| !path.starts_with("std."));
    ACTIVE.with(|cell| {
        let table = cell.borrow();
        let module = project.and_then(|path| table.as_ref()?.get(path));
        module.is_some_and(|m| m.unexported_fns.iter().any(|f| f == name))
    })
}

/// Resolve a bare imported function using the current module's captured
/// imports. A single imported owner wins over unimported siblings; multiple
/// owners or a missing imported symbol return `None` so the checker refuses
/// the unresolved/ambiguous spelling before native lowering.
/// A name declared `extern "C"` in the current file resolves to that
/// declaration, never to an import-scoped std export of the same name.
pub(crate) fn lookup_visible_fn(
    owner: Option<&str>,
    name: &str,
) -> Option<super::module_table::ExportedFn> {
    lookup_visible_fn_owned(owner, name).map(|(_, function)| function)
}

/// [`lookup_visible_fn`] with the module that declares the selected function,
/// whose scope its signature types are written in. The module is `None` when
/// several modules export the same signature: no single scope applies.
pub(crate) fn lookup_visible_fn_owned(
    owner: Option<&str>,
    name: &str,
) -> Option<(Option<String>, super::module_table::ExportedFn)> {
    resolve_visible(owner, name)
        .map(|(module, unique, function)| (unique.then_some(module), function))
}

/// Return all typed function signatures visible to the current module, each with its owner. This
/// applies the same owner selection as [`lookup_visible_fn`], omitting
/// ambiguous names so lowering cannot register an arbitrary ABI. A std function that no
/// imported module hides is kept with its types, also without its import (`bare_select`).
pub(crate) fn visible_fns(owner: Option<&str>) -> Vec<(String, super::module_table::ExportedFn)> {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return Vec::new();
            };
            let mut by_name: BTreeMap<&str, Vec<(&str, &super::module_table::ExportedFn)>> =
                BTreeMap::new();
            for (module, function) in table.all_exported_fn_refs() {
                if local_extern_hides(&function.name) {
                    continue;
                }
                by_name
                    .entry(&function.name)
                    .or_default()
                    .push((module, function));
            }
            for (name, candidates) in by_name.iter_mut() {
                let imports = resolved.borrow();
                bare_select::drop_private(table, owner, name, imports.as_ref(), candidates);
            }
            let in_c = bare_select::declared_in_c(owner, &captured, table);
            by_name
                .into_values()
                .filter_map(|found| bare_select::select(&found, owner, &captured, &in_c))
                .collect()
        })
    })
}

/// C ABIs follow the captured import-owner selection of MIND functions: an unimported sibling must
/// not erase or substitute a selected C declaration.
pub(crate) fn visible_externs(owner: Option<&str>) -> Vec<super::module_table::ExportedExtern> {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return Vec::new();
            };
            let mut by_name = BTreeMap::<&str, Vec<_>>::new();
            for (module, function) in table.all_exported_extern_refs() {
                by_name
                    .entry(&function.name)
                    .or_default()
                    .push((module, function));
            }
            by_name
                .into_iter()
                .filter_map(|(name, mut candidates)| {
                    bare_select::keep_variant(table, (owner, name), |_| false, &mut candidates);
                    if let Some(owner) = owner {
                        let mut owned = candidates.iter().filter(|(module, _)| *module == owner);
                        if let Some((_, function)) = owned.next() {
                            return owned
                                .all(|(_, other)| *other == *function)
                                .then(|| (*function).clone());
                        }
                    }
                    let mut selected = candidates.iter().filter(|(module, _)| {
                        captured
                            .as_ref()
                            .is_none_or(|targets| targets.contains(*module))
                    });
                    let first = selected.next()?;
                    if selected.next().is_some() {
                        (captured.is_none()
                            && candidates.iter().all(|(_, function)| *function == first.1))
                        .then(|| (*first.1).clone())
                    } else {
                        Some(first.1.clone())
                    }
                })
                .collect()
        })
    })
}

/// Whether a bare exported symbol is uniquely visible to the current module.
/// Imported owners are authoritative when present; otherwise the legacy
/// whole-project metadata surface remains available only for one owner.
pub(crate) fn symbol_visible(owner: Option<&str>, name: &str) -> bool {
    if local_extern_hides(name) {
        return false;
    }
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return false;
            };
            let mut selected = table
                .exported_symbol_candidate_refs(name)
                .into_iter()
                .filter(|module| bare_module_visible(module, owner, &captured));
            selected.next().is_some() && selected.next().is_none()
        })
    })
}

/// Whether a module that `owner` imports exports `name`: a list of `owner` can give it on.
#[cfg(feature = "ffi-c-user")]
pub(crate) fn imported_name(owner: Option<&str>, name: &str) -> bool {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let owners = table
                .iter()
                .flat_map(|t| t.exported_symbol_candidate_refs(name));
            let mut others = owners.filter(|module| owner != Some(*module));
            others.any(|module| bare_module_visible(module, owner, &captured))
        })
    })
}

/// Whether `owner` sees `name` only in modules that have it without `pub`.
pub(crate) fn only_unshown(owner: Option<&str>, name: &str) -> bool {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return false;
            };
            let mut seen = table
                .exported_symbol_candidate_refs(name)
                .into_iter()
                .filter(|module| bare_module_visible(module, owner, &captured))
                .peekable();
            seen.peek().is_some() && seen.all(|module| table.is_unshown(module, name))
        })
    })
}

/// Resolve a bare symbol for the current owner; empty without project scope.
pub(crate) fn current_symbol_exported(name: &str) -> bool {
    symbol_visible(
        crate::qualified_enums::current_module_path().as_deref(),
        name,
    )
}

pub(crate) fn is_qualified_posix_call(span: crate::ast::Span) -> bool {
    QUALIFIED_POSIX_CALLS.with(|cell| cell.borrow().contains(&(span.start(), span.end())))
}

fn qualified_import_target(span: crate::ast::Span, name: &str, is_call: bool) -> Option<String> {
    if is_call && is_qualified_posix_call(span) {
        return Some(IMPORT_SCOPED_MODULE.to_string());
    }
    let owner = crate::qualified_enums::current_module_path()?;
    ACTIVE_QUALIFIED_IMPORTS.with(|refs| {
        refs.borrow()
            .as_ref()?
            .get(&(owner, span.start(), span.end(), name.to_string(), is_call))
            .cloned()
    })
}

/// Whether this span is a validated evaluator namespace value reference.
pub(crate) fn qualified_import_value(span: crate::ast::Span, name: &str) -> bool {
    qualified_import_target(span, name, false).is_some() || qualified::written_value(span, name)
}

/// Resolve a validated evaluator namespace call to its defining signature.
/// Explicitly exported functions carry signatures in the same table as
/// auto-exported functions; a missing signature remains a loose i64 call.
pub(crate) fn qualified_import_fn(
    span: crate::ast::Span,
    name: &str,
) -> Option<super::module_table::ExportedFn> {
    let target = qualified_import_target(span, name, true)?;
    ACTIVE.with(|active| {
        active
            .borrow()
            .as_ref()?
            .get(&target)?
            .exported_fns
            .iter()
            .find(|f| f.name == name)
            .cloned()
    })
}

#[path = "unread_calls.rs"]
mod unread_calls;
pub(crate) use unread_calls::{any_unread_end, function_says, unread_end};

/// True when a module of the program that `items` imports has a `pub` or exported function
/// `name`.
pub(crate) fn imported_shows(items: &[crate::ast::Node], name: &str) -> bool {
    let current = crate::qualified_enums::current_module_path();
    items.iter().any(|item| match item {
        crate::ast::Node::Block { stmts, .. } => imported_shows(stmts, name),
        crate::ast::Node::Import { path, .. } => resolve_import(current.as_deref(), path)
            .filter(|module| !module.starts_with("std."))
            .is_some_and(|module| {
                with(|table| {
                    let found = table.and_then(|table| table.get(&module));
                    found.is_some_and(|e| {
                        e.exported_fns.iter().any(|f| f.name == name)
                            && !e.unshown.iter().any(|n| n == name)
                    })
                })
            }),
        _ => false,
    })
}

/// For a call of a function of a project module (not `std`): `(written with its
/// module, the function carries `#[deterministic]`)`. `None` for other calls.
pub(crate) fn imported_mark(span: crate::ast::Span, name: &str) -> Option<(bool, bool)> {
    let current = crate::qualified_enums::current_module_path();
    let (owner, written) = match lookup_qualified_fn(span, name) {
        QualifiedFn::Found(owner, _) => (Some(owner), true),
        QualifiedFn::Bare => (lookup_visible_fn_owned(current.as_deref(), name)?.0, false),
        QualifiedFn::Missing => return None,
    };
    with(|table| {
        let table = table?;
        // Without one owner (modules share the signature) each needs the mark.
        let all = table.exported_fn_candidate_refs(name);
        let mut owners: Vec<&str> = all.iter().map(|(module, _)| *module).collect();
        owners.retain(|m| !m.starts_with("std.") && owner.as_deref().is_none_or(|o| o == *m));
        let has = |m: &&str| {
            let marked = table.get(m).map(|e| &e.marked);
            marked.is_some_and(|all| all.iter().any(|n| n == name))
        };
        (!owners.is_empty()).then(|| (written, owners.iter().all(has)))
    })
}

/// Return all bare exported symbols that have exactly one visible owner.
/// Building this set once lets import injection avoid an all-module scan for
/// every exported name while retaining the legacy whole-table behavior when
/// no captured project scope is installed.
pub(crate) fn visible_symbols(owner: Option<&str>) -> BTreeSet<String> {
    ACTIVE_RESOLVED_IMPORTS.with(|resolved| {
        let captured = captured_import_targets_from_map(resolved.borrow().as_ref(), owner);
        ACTIVE.with(|active| {
            let table = active.borrow();
            let Some(table) = table.as_ref() else {
                return BTreeSet::new();
            };
            let allow = |module: &str| bare_module_visible(module, owner, &captured);
            let mut function_names = BTreeSet::<&str>::new();
            for (module, function) in table.all_exported_fn_refs() {
                if allow(module) {
                    function_names.insert(&function.name);
                }
            }
            let mut counts = BTreeMap::<String, u8>::new();
            for (module, name) in table.all_exported_symbol_refs() {
                if local_extern_hides(name) || !allow(module) {
                    continue;
                }
                // An imported extern must not compete with a user `pub fn`
                // of the same name. Count the function. Skip the extern.
                let extern_only = table.get(module).is_some_and(|exports| {
                    exports.exported_externs.iter().any(|ext| ext.name == name)
                        && exports.exported_fns.iter().all(|fun| fun.name != name)
                });
                if extern_only && function_names.contains(name) {
                    continue;
                }
                let count = counts.entry(name.to_owned()).or_default();
                *count = count.saturating_add(1);
            }
            counts
                .into_iter()
                .filter_map(|(name, count)| (count == 1).then_some(name))
                .collect()
        })
    })
}

/// True on the executable route: import targets were recorded for the
/// collision preflight and no scope map is installed. The shared-library
/// route installs the scope map and keeps the name check.
pub(crate) fn executable_collision_record() -> bool {
    let scoped = ACTIVE_RESOLVED_IMPORTS.with(|cell| cell.borrow().is_some());
    if scoped {
        return false;
    }
    COLLISION_IMPORTS.with(|cell| cell.borrow().is_some())
}

/// Whether an imported typed function would collide with a local definition
/// in the native link unit. Until linker symbols carry their defining owner,
/// the runnable-artifact preflight refuses this shape before lowering can let
/// clang report a duplicate symbol.
pub(crate) fn imported_fn_conflicts_with_local(owner: Option<&str>, name: &str) -> bool {
    let Some(targets) = collision_targets(owner) else {
        return false;
    };
    ACTIVE.with(|active| {
        let table = active.borrow();
        let Some(table) = table.as_ref() else {
            return false;
        };
        table
            .exported_fn_candidate_refs(name)
            .into_iter()
            .any(|(module, _)| targets.contains(module))
    })
}

/// Installs a table and restores the previous value on every exit path.
pub(crate) struct Guard {
    previous: Option<ModuleTable>,
    previous_legacy_scope: bool,
}

impl Guard {
    pub(crate) fn install(table: ModuleTable) -> Self {
        let previous = ACTIVE.with(|cell| cell.borrow_mut().replace(table));
        let previous_legacy_scope = LEGACY_VISIBLE_SCOPE.with(|cell| cell.replace(false));
        Self {
            previous,
            previous_legacy_scope,
        }
    }

    pub(crate) fn install_legacy(table: ModuleTable) -> Self {
        let previous = ACTIVE.with(|cell| cell.borrow_mut().replace(table));
        let previous_legacy_scope = LEGACY_VISIBLE_SCOPE.with(|cell| cell.replace(true));
        Self {
            previous,
            previous_legacy_scope,
        }
    }
}

/// Installs captured owner-aware import bindings and restores the previous
/// map on every exit path. Kept separate from the export-table guard so the
/// pre-existing table API remains unchanged for non-project callers.
pub(crate) struct ResolvedImportsGuard {
    previous: Option<ResolvedImportMap>,
}

/// Installs the validated namespace references for one evaluator module and
/// restores the previous set on every exit path.
pub(crate) struct QualifiedImportsGuard {
    previous: Option<QualifiedImportMap>,
}

impl QualifiedImportsGuard {
    pub(crate) fn install(refs: QualifiedImportMap) -> Self {
        let previous = ACTIVE_QUALIFIED_IMPORTS.with(|cell| cell.borrow_mut().replace(refs));
        Self { previous }
    }
}

impl Drop for QualifiedImportsGuard {
    fn drop(&mut self) {
        ACTIVE_QUALIFIED_IMPORTS.with(|cell| *cell.borrow_mut() = self.previous.take());
    }
}

impl ResolvedImportsGuard {
    pub(crate) fn install(imports: ResolvedImportMap) -> Self {
        let previous = ACTIVE_RESOLVED_IMPORTS.with(|cell| cell.borrow_mut().replace(imports));
        Self { previous }
    }
}

impl Drop for ResolvedImportsGuard {
    fn drop(&mut self) {
        ACTIVE_RESOLVED_IMPORTS.with(|cell| *cell.borrow_mut() = self.previous.take());
    }
}

/// Installs executable-route import targets for the collision preflight
/// and restores the previous record on drop. Lookup does not read it.
pub(crate) struct CollisionImportsGuard {
    previous: Option<ResolvedImportMap>,
}

impl CollisionImportsGuard {
    pub(crate) fn install(imports: ResolvedImportMap) -> Self {
        let previous = COLLISION_IMPORTS.with(|cell| cell.borrow_mut().replace(imports));
        Self { previous }
    }
}

impl Drop for CollisionImportsGuard {
    fn drop(&mut self) {
        COLLISION_IMPORTS.with(|cell| *cell.borrow_mut() = self.previous.take());
    }
}

/// Captured import targets the collision preflight consults.
///
/// The scope map and the collision map are unioned. Bare-name lookup reads
/// only the scope map. The collision map adds `pub import` targets the scope
/// map does not record. The executable route has no scope map, so it reads
/// the collision map alone.
fn collision_targets(owner: Option<&str>) -> Option<BTreeSet<String>> {
    let scoped = ACTIVE_RESOLVED_IMPORTS
        .with(|resolved| captured_import_targets_from_map(resolved.borrow().as_ref(), owner));
    let recorded = COLLISION_IMPORTS
        .with(|cell| captured_import_targets_from_map(cell.borrow().as_ref(), owner));
    match (scoped, recorded) {
        (Some(mut left), Some(right)) => {
            left.extend(right);
            Some(left)
        }
        (Some(left), None) => Some(left),
        (None, right) => right,
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.with(|cell| *cell.borrow_mut() = self.previous.take());
        LEGACY_VISIBLE_SCOPE.with(|cell| cell.set(self.previous_legacy_scope));
    }
}

#[cfg(test)]
#[path = "active_module_table_extern_abi_tests.rs"]
mod extern_abi_tests;
