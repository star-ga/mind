// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Manifest-bounded dependency capture for the tree-evaluated test runner.

use std::path::Path;

#[cfg(feature = "cross-module-imports")]
#[path = "file_checks.rs"]
mod file_checks;
#[cfg(feature = "cross-module-imports")]
use super::top_level::qualify_module_declarations;
#[cfg(feature = "cross-module-imports")]
use crate::ast::Module;
use crate::ast::Node;
#[cfg(feature = "cross-module-imports")]
use crate::eval::EvalBindingKind;
use crate::eval::EvalBindings;
#[cfg(feature = "cross-module-imports")]
use file_checks::check_file;

#[cfg(feature = "cross-module-imports")]
mod bare_calls;
#[cfg(feature = "cross-module-imports")]
mod typecheck_paths;
#[cfg(feature = "cross-module-imports")]
use typecheck_paths::resolve_typecheck_imports;

#[derive(Default)]
pub(super) struct EvalSupport {
    pub(super) imported_items: Vec<Node>,
    pub(super) bindings: EvalBindings,
    pub(super) entry_owner: Option<String>,
    pub(super) setup_error: Option<String>,
    /// Whole-project enum registry captured with the import closure.
    /// `mindc test` re-parses the entry on a worker thread, where the
    /// discovery thread's registry guard is already gone. Without this
    /// snapshot the re-parse cannot see an imported unit variant.
    #[cfg(feature = "cross-module-imports")]
    pub(super) enums: Option<crate::ir::GlobalEnums>,
    /// `std.<name>` modules the project supplies itself (spec/v1.0/stdlib.md,
    /// "use std.<name> resolution", rule 2); their imports are not unknown.
    #[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
    pub(super) project_std: std::collections::BTreeSet<String>,
    /// The paths of the entry that read a local and no module: the worker parses the entry
    /// again, without the module table that answers this.
    #[cfg(feature = "cross-module-imports")]
    pub(super) local_reads: std::collections::BTreeSet<(usize, usize)>,
}

#[cfg(feature = "cross-module-imports")]
fn bind_import_refs(
    owner: &str,
    imports: &[Vec<String>],
    words: &crate::parser::import_words::Words,
    references: Vec<crate::parser::EvalImportRef>,
    scope: &crate::project::single_file_scope::ProjectScope,
    bindings: &mut EvalBindings,
    qualified_refs: &mut std::collections::BTreeMap<(String, usize, usize, String, bool), String>,
) -> Result<(), String> {
    use crate::parser::EvalImportRefKind;

    for reference in references {
        let code = match reference.kind {
            EvalImportRefKind::Call => "E2003",
            EvalImportRefKind::Value => "E2002",
        };
        let word = reference.qualifier.join(".");
        let import = bare_calls::meant_import(owner, &word, (imports, words), scope, &reference);
        let import = match import {
            Ok(Some(import)) => import,
            Ok(None) => {
                return Err(format!(
                    "error[type-check][{code}]: ambiguous evaluator import qualifier `{word}` in module `{owner}`"
                ));
            }
            Err(why) => {
                return Err(format!(
                    "error[type-check][E2002]: `{word}` {why} (module `{owner}`)"
                ));
            }
        };
        if scope.resolve_import_path(owner, import).is_none() {
            return Err(format!(
                "error[type-check][{code}]: unresolved evaluator import `{}` in module `{owner}`",
                import.join(".")
            ));
        }
        let Some(target_owner) = bare_calls::declaring(scope, owner, import, &reference) else {
            return Err(format!(
                "error[type-check][{code}]: imported symbol `{}.{}` is private or unresolved in module `{owner}`",
                import.join("."),
                reference.symbol
            ));
        };
        bindings.insert(
            owner,
            reference.span,
            match reference.kind {
                EvalImportRefKind::Call => EvalBindingKind::Call,
                EvalImportRefKind::Value => EvalBindingKind::Value,
            },
            target_owner,
            &reference.symbol,
        );
        qualified_refs.insert(
            (
                owner.to_string(),
                reference.span.start(),
                reference.span.end(),
                reference.symbol,
                matches!(reference.kind, EvalImportRefKind::Call),
            ),
            target_owner.to_string(),
        );
    }
    Ok(())
}

/// Bind the bare constants `owner` may reference from the exported constants
/// of the project modules its own imports select, mirroring the type checker's
/// lexical-then-imported order for unqualified names. Bundled `std` modules
/// keep their established resolution and are not bound here.
#[cfg(feature = "cross-module-imports")]
fn bind_bare_imported_values(
    owner: &str,
    imports: &[Vec<String>],
    scope: &crate::project::single_file_scope::ProjectScope,
    linked_owners: &std::collections::BTreeSet<String>,
    bindings: &mut EvalBindings,
) {
    for import in imports {
        let Some(target) = scope.resolve_import_path(owner, import) else {
            continue;
        };
        if target == owner || target.starts_with("std.") || !linked_owners.contains(target) {
            continue;
        }
        let Some(source) = scope
            .sources()
            .iter()
            .find(|source| source.module_path() == target)
        else {
            continue;
        };
        for item in super::top_level::refs(&source.module().items) {
            if let Node::Const { name, .. } = item {
                if scope.resolves_imported_symbol(owner, import, name) {
                    bindings.insert_imported_value(owner, target, name);
                }
            }
        }
    }
}

/// Capture the same manifest-bounded import closure used by `check` and native
/// builds. Declarations retain an internal lexical owner, while import
/// references are bound by `(owner file, source span)` to the exact captured
/// module selected by that file's own import declaration.
#[cfg(feature = "cross-module-imports")]
pub(super) fn prepare_eval_support(path: &Path, source: &str) -> EvalSupport {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::project::single_file_scope::{Discovery, discover_with_source};

    let discovery = match discover_with_source(path, crate::project::DEFAULT_TARGET_BLOCK, source) {
        Ok(discovery) => discovery,
        Err(error) => {
            return EvalSupport {
                setup_error: Some(format!("project import resolution failed: {error}")),
                ..EvalSupport::default()
            };
        }
    };

    match discovery {
        Discovery::SingleTranslationUnit => EvalSupport {
            setup_error: check_file(path, source),
            ..EvalSupport::default()
        },
        Discovery::MissingProject(imports) => EvalSupport {
            setup_error: Some(crate::project::single_file_scope::missing_project(&imports)),
            ..EvalSupport::default()
        },
        Discovery::Project(scope) => {
            use bare_calls::bind_bare_imported_calls;
            use std::collections::VecDeque;

            let _scope_guard = scope.install();
            // A bare call means here the function that it means in a build.
            #[cfg(feature = "mlir-build")]
            let _unit = crate::project::LinkedUnitScope::open();
            #[cfg(feature = "mlir-build")]
            crate::project::substrate_link::open_link_names(&scope);
            let entry = scope
                .entry()
                .canonicalize()
                .unwrap_or_else(|_| scope.entry().to_path_buf());
            let linked_owners = scope
                .linked_sources()
                .map(|captured| captured.module_path().to_string())
                .collect::<BTreeSet<_>>();
            let mut imported_items = Vec::new();
            let mut bindings = EvalBindings::default();
            let mut entry_owner = None;
            let mut linked_modules = BTreeMap::<String, Module>::new();
            let mut module_dependencies = BTreeMap::<String, BTreeSet<String>>::new();
            let mut std_queue = VecDeque::<String>::new();
            let mut qualified_refs = std::collections::BTreeMap::new();
            let mut entry_reads = BTreeSet::new();

            for captured in scope.linked_sources() {
                // The parser asks what a name means in this file, not in the one that is tested.
                let _module_guard =
                    crate::qualified_enums::ModuleGuard::install(captured.module_path());
                let parsed = match crate::parser::parse_for_eval(captured.source()) {
                    Ok(parsed) => parsed,
                    Err(errors) => {
                        return EvalSupport {
                            setup_error: Some(format!(
                                "project import evaluation parse failed for `{}`: {}",
                                captured.module_path(),
                                errors
                                    .iter()
                                    .map(ToString::to_string)
                                    .collect::<Vec<_>>()
                                    .join("; ")
                            )),
                            ..EvalSupport::default()
                        };
                    }
                };
                if let Some(refused) = check_file(captured.path(), captured.source()) {
                    return EvalSupport {
                        setup_error: Some(refused),
                        ..EvalSupport::default()
                    };
                }
                let imports = super::top_level::refs(&parsed.module.items)
                    .into_iter()
                    .filter_map(|item| match item {
                        Node::Import { path, .. } => Some(path.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                #[cfg(feature = "mlir-build")]
                bare_calls::bind_contested_calls(
                    captured.module_path(),
                    &parsed.module,
                    &mut bindings,
                );
                // A path that reads a local asks no module for a symbol.
                let reads = crate::type_checker::local_qualifier::local_reads(&parsed.module);
                let mut import_refs = parsed.import_refs.clone();
                import_refs.retain(|r| !reads.contains(&(r.span.start(), r.span.end())));
                if let Err(error) = bind_import_refs(
                    captured.module_path(),
                    &imports,
                    &crate::parser::import_words::Words::of(&parsed.module),
                    import_refs,
                    &scope,
                    &mut bindings,
                    &mut qualified_refs,
                ) {
                    return EvalSupport {
                        setup_error: Some(error),
                        ..EvalSupport::default()
                    };
                }
                bind_bare_imported_calls(
                    captured.module_path(),
                    &imports,
                    &scope,
                    &linked_owners,
                    &mut bindings,
                );
                bind_bare_imported_values(
                    captured.module_path(),
                    &imports,
                    &scope,
                    &linked_owners,
                    &mut bindings,
                );
                let _qualified_guard =
                    crate::project::active_module_table::QualifiedImportsGuard::install(
                        qualified_refs.clone(),
                    );
                let captured_path = captured
                    .path()
                    .canonicalize()
                    .unwrap_or_else(|_| captured.path().to_path_buf());
                let is_entry = captured_path == entry;
                // Type validation must see the same exact import owner selected
                // during manifest discovery. A source-level `import schema`
                // can resolve to `crate.src.schema`; reconstructing it as
                // `crate.schema` loses qualified exported types before test
                // evaluation starts.
                let (typecheck_module, _as_written) =
                    resolve_typecheck_imports(&parsed.module, captured.module_path(), &scope);
                let unresolved = crate::type_checker::check_module_types(
                    &typecheck_module,
                    captured.source(),
                    &crate::type_checker::TypeEnv::default(),
                )
                .into_iter()
                .filter(|diag| {
                    // An unresolved bare call in a linked module is deferred to execution: it is
                    // `unsupported operation` there unless an import of that module exports the
                    // callee (`bind_bare_imported_calls`). `bind_import_refs` above judged the
                    // names with a module, so no private imported symbol passes here.
                    // A function has no value: `limits.f[0] = 7` would be a store in the `f` of the
                    // reader.
                    matches!(
                        diag.code,
                        "E2002" | "E2730" | crate::type_checker::FN_AS_VALUE_CODE
                    ) || (is_entry && crate::type_checker::resolve::module_lets::of_entry(diag))
                        || crate::type_checker::qualified_imports::not_exported(diag)
                        || crate::type_checker::alias_cycles::through_itself(diag)
                })
                .map(|diag| crate::diagnostics::render(captured.source(), &diag))
                .chain(
                    crate::type_checker::grad_rules::refuse(
                        &typecheck_module,
                        captured.source(),
                        Some(&captured.path().display().to_string()),
                    )
                    .err(),
                )
                .collect::<Vec<_>>();
                if !unresolved.is_empty() {
                    return EvalSupport {
                        setup_error: Some(unresolved.join("\n")),
                        ..EvalSupport::default()
                    };
                }
                for import in &imports {
                    if let Some(target) = scope.resolve_import_path(captured.module_path(), import)
                    {
                        if linked_owners.contains(target) || target.starts_with("std.") {
                            module_dependencies
                                .entry(captured.module_path().to_string())
                                .or_default()
                                .insert(target.to_string());
                            if target.starts_with("std.") {
                                std_queue.push_back(target.to_string());
                            }
                        }
                    }
                }

                if captured_path == entry {
                    entry_owner = Some(captured.module_path().to_string());
                    entry_reads = reads;
                    continue;
                }

                let read = crate::type_checker::local_qualifier::apply(&parsed.module, &reads);
                let mut linked_module = read.unwrap_or(parsed.module);
                qualify_module_declarations(&mut linked_module, captured.module_path(), true);
                linked_modules.insert(captured.module_path().to_string(), linked_module);
            }

            let mut loaded_std = BTreeSet::new();
            while let Some(owner) = std_queue.pop_front() {
                if !loaded_std.insert(owner.clone()) {
                    continue;
                }
                let Some(source) = crate::project::stdlib::std_source(&owner) else {
                    return EvalSupport {
                        setup_error: Some(format!("unresolved bundled evaluator module `{owner}`")),
                        ..EvalSupport::default()
                    };
                };
                let parsed = match crate::parser::parse_for_eval(source) {
                    Ok(parsed) => parsed,
                    Err(errors) => {
                        return EvalSupport {
                            setup_error: Some(format!(
                                "bundled evaluator parse failed for `{owner}`: {}",
                                errors
                                    .iter()
                                    .map(ToString::to_string)
                                    .collect::<Vec<_>>()
                                    .join("; ")
                            )),
                            ..EvalSupport::default()
                        };
                    }
                };
                let imports = super::top_level::refs(&parsed.module.items)
                    .into_iter()
                    .filter_map(|item| match item {
                        Node::Import { path, .. } => Some(path.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                for import in &imports {
                    let Some(target) = scope.resolve_import_path(&owner, import) else {
                        return EvalSupport {
                            setup_error: Some(format!(
                                "unresolved evaluator import `{}` in bundled module `{owner}`",
                                import.join(".")
                            )),
                            ..EvalSupport::default()
                        };
                    };
                    module_dependencies
                        .entry(owner.clone())
                        .or_default()
                        .insert(target.to_string());
                    std_queue.push_back(target.to_string());
                }
                if let Err(error) = bind_import_refs(
                    &owner,
                    &imports,
                    &crate::parser::import_words::Words::of(&parsed.module),
                    parsed.import_refs,
                    &scope,
                    &mut bindings,
                    &mut qualified_refs,
                ) {
                    return EvalSupport {
                        setup_error: Some(error),
                        ..EvalSupport::default()
                    };
                }
                bind_bare_imported_calls(&owner, &imports, &scope, &linked_owners, &mut bindings);
                let mut module = parsed.module;
                qualify_module_declarations(&mut module, &owner, true);
                linked_modules.insert(owner, module);
            }

            fn visit(
                owner: &str,
                dependencies: &BTreeMap<String, BTreeSet<String>>,
                modules: &BTreeMap<String, Module>,
                visiting: &mut BTreeSet<String>,
                visited: &mut BTreeSet<String>,
                order: &mut Vec<String>,
            ) {
                if visited.contains(owner) || !modules.contains_key(owner) {
                    return;
                }
                // A module-import cycle is ordered deterministically here. Any
                // cyclic const initializer still fails when its unavailable
                // peer is evaluated; function-only cycles remain executable.
                if !visiting.insert(owner.to_string()) {
                    return;
                }
                if let Some(required) = dependencies.get(owner) {
                    for dependency in required {
                        visit(dependency, dependencies, modules, visiting, visited, order);
                    }
                }
                visiting.remove(owner);
                if visited.insert(owner.to_string()) {
                    order.push(owner.to_string());
                }
            }

            let mut order = Vec::new();
            let mut visiting = BTreeSet::new();
            let mut visited = BTreeSet::new();
            for owner in linked_modules.keys() {
                visit(
                    owner,
                    &module_dependencies,
                    &linked_modules,
                    &mut visiting,
                    &mut visited,
                    &mut order,
                );
            }
            for owner in order {
                append_declarations(&linked_modules[&owner].items, &mut imported_items);
            }
            // The declared widths of the fields of an imported struct govern its values.
            let linked = linked_modules.values().map(|module| &module.items[..]);
            imported_items.extend(sole_structs(linked));

            let project_std = scope
                .sources()
                .iter()
                .map(|source| {
                    source
                        .module_path()
                        .trim_start_matches("crate.")
                        .to_string()
                })
                .filter(|path| path.starts_with("std."))
                .collect();
            EvalSupport {
                imported_items,
                bindings,
                entry_owner,
                setup_error: None,
                enums: Some(scope.enums().clone()),
                project_std,
                local_reads: entry_reads,
            }
        }
    }
}

#[cfg(feature = "cross-module-imports")]
fn append_declarations(items: &[Node], out: &mut Vec<Node>) {
    for item in super::top_level::refs(items) {
        match item {
            Node::FnDef(..) | Node::Const { .. } | Node::Let { .. } => out.push(item.clone()),
            _ => {}
        }
    }
}

/// The structs that one module alone declares. The evaluator knows a record by its bare
/// name, so a name that two modules declare gets the fields of neither.
#[cfg(feature = "cross-module-imports")]
fn sole_structs<'a>(modules: impl Iterator<Item = &'a [Node]>) -> Vec<Node> {
    let mut found: std::collections::BTreeMap<&str, Option<&Node>> = Default::default();
    for items in modules {
        for item in super::top_level::refs(items) {
            if let Node::StructDef { name, .. } = item {
                found
                    .entry(name.as_str())
                    .and_modify(|held| *held = None)
                    .or_insert(Some(item));
            }
        }
    }
    found.into_values().flatten().cloned().collect()
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn prepare_eval_support(_path: &Path, _source: &str) -> EvalSupport {
    EvalSupport::default()
}
