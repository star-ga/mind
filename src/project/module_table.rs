// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Cross-module import resolution — module table (Phase 10.6 item 9 /
//! Phase 15 self-hosting prerequisite).
//!
//! `use crate::foo::bar` parses into `Node::Import { path }`; without this
//! table a multi-file MIND program (a compiler is many files) cannot resolve
//! a symbol declared in another file.
//!
//! This module is the `ModuleTable` and its population from parsed sources.
//!
//! A module's public surface is its `export { ... }` block names
//! (parser treats bare `pub` as a no-op; module visibility is the
//! export block — see `src/parser/mod.rs`), consistent with RFC 0002.
//!
//! Gated entirely behind `feature = "cross-module-imports"`: the default
//! build never compiles this file.

use std::collections::BTreeMap;

use crate::ast::{FnDefData, Module, Node, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::project::one_read::Tree;
use crate::test::std_import_fns::std_link_set::in_no_build;

#[path = "exported_extern.rs"]
mod exported_extern;
pub(crate) mod foreign_aliases;
#[path = "module_table_index.rs"]
mod index;
#[path = "members.rs"]
pub(crate) mod members;
#[path = "module_table_units.rs"]
mod units;
pub use exported_extern::ExportedExtern;

/// Per-fn signature carried alongside the exported name list — RFC
/// 0005 Phase B.  Phase A let `use std.vec` make `vec_push` callable
/// at the type-checker level as a `ScalarI64`-returning intrinsic-
/// shape; Phase B carries the imported fn's full param + return
/// types so the import site can validate arity and per-arg types
/// against the declaration in the source module.
///
/// Functions and `extern "C"` declarations populate this; other exports are name-only. With an
/// `export { ... }` block, only the functions that it names are here.
#[derive(Debug, Clone)]
pub struct ExportedFn {
    pub name: String,
    /// Source generic parameters are declaration authority, even though the
    /// current project table does not monomorphize them. Consumers must not
    /// mistake a non-empty list for a concrete, owner-qualified function.
    pub type_params: Vec<String>,
    pub param_types: Vec<TypeAnn>,
    pub(crate) param_names: Vec<String>,
    pub ret_type: Option<TypeAnn>,
    /// For each parameter: whether the body only reads a string given there
    /// (`string_reads`). A missing entry is no promise.
    #[cfg_attr(
        not(any(feature = "mlir-lowering", feature = "mlir-build")),
        allow(dead_code)
    )]
    pub(crate) read_only_params: Vec<bool>,
}

/// Type-only metadata for an enum exported by a module. Enum definitions do
/// not occupy the runtime value namespace, but their variants and payloads are
/// part of the module's type surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedEnum {
    pub name: String,
    pub variants: Vec<ExportedEnumVariant>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedEnumVariant {
    pub name: String,
    pub payload: Vec<TypeAnn>,
    pub field_names: Vec<String>,
    /// See [`crate::ast::EnumVariant::number`].
    pub number: i64,
}

/// The public symbols a single module exports.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModuleExports {
    /// Dotted module path, e.g. `crate.lexer.token`.
    pub module_path: String,
    /// Exported names that [`ModuleTable::prune_exported`] took off `exported`. They are public,
    /// so a reference that is written with its module still has a declared type.
    pub withheld: Vec<String>,
    /// Names declared in this module's `export { ... }` block(s),
    /// sorted + deduplicated for deterministic resolution.
    pub exported: Vec<String>,
    /// The signature of each function in `exported` and of each method, sorted by name.
    pub exported_fns: Vec<ExportedFn>,
    /// The methods of the types that the export list leaves out: a value has them all the same.
    pub(crate) kept_methods: Vec<ExportedFn>,
    /// `extern "C"` declarations. Kept off `exported_fns` so a cross-module
    /// call is not typed as an ordinary MIND `func.call`. The lowerer emits
    /// `ExternFnDecl` from this list and uses the C return map.
    pub exported_externs: Vec<ExportedExtern>,
    /// Type-only enum metadata. Kept separate from `exported` so enum types
    /// never become callable/runtime values merely because they are public.
    pub exported_enums: Vec<ExportedEnum>,
    /// The names of the module, for a name that is written behind it.
    pub(crate) names: members::Names,
    /// The functions that give no value and the parts whose type is unit: `unit_values::units`.
    pub units: Vec<(String, String)>,
    /// Functions that an `export { ... }` block leaves out. No import sees
    /// them, but each one is a symbol of the linked program.
    pub unexported_fns: Vec<String>,
    /// Functions and constants without `pub` on the auto-export path.
    pub unshown: Vec<String>,
    /// Each function and method of an `impl`, with the names of its parameters and the type that
    /// its `impl` names, also where the export list leaves it out: `value.name()` reaches it.
    pub fn_params: BTreeMap<String, (Vec<String>, Option<String>)>,
    /// Functions that carry `#[deterministic]` or `#[q16]` (RFC 0012 §5.1).
    pub marked: Vec<String>,
    /// Each name that the module declares, with each variant of its enums, also one that no
    /// import gets: a local with the module's name may not take such a member.
    pub(crate) declared: Vec<String>,
}

/// Maps dotted module path -> its exported surface.
#[derive(Debug, Clone, Default)]
pub struct ModuleTable {
    modules: index::Modules,
}

impl ModuleTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `module` has `name` as a function or a constant without `pub`.
    pub(crate) fn is_unshown(&self, module: &str, name: &str) -> bool {
        let has = |m: &ModuleExports| m.unshown.iter().any(|n| n == name);
        self.modules.get(module).is_some_and(has)
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    pub fn get(&self, module_path: &str) -> Option<&ModuleExports> {
        self.modules.get(module_path)
    }

    /// Resolve an import path against canonical `crate.*` module keys.
    pub fn get_import(&self, import_path: &[String]) -> Option<&ModuleExports> {
        let key = import_path.join(".");
        self.get(&key).or_else(|| {
            (!key.starts_with("crate."))
                .then(|| format!("crate.{key}"))
                .and_then(|key| self.get(&key))
        })
    }

    /// Insert a module's exports. A re-inserted path overwrites
    /// (last-write-wins); callers feed sources in a deterministic order.
    pub fn insert(&mut self, exports: ModuleExports) {
        let path = exports.module_path.clone();
        self.modules.insert(path, exports.into());
    }

    /// Remove `names` from every module's exported value surface. Used to drop
    /// POISONED cross-module const names — a const defined with CONFLICTING
    /// values in more than one module (see `build_project_consts`) — so a
    /// cross-module reference to such a name is reported unresolved (E2002) and
    /// fails closed with a clean diagnostic, instead of resolving here and then
    /// reaching the value-less fail-closed panic in lowering. A module's OWN use
    /// of the const is unaffected: it resolves against the module's local scope /
    /// MODULE_CONSTS, not this cross-module surface. No-op when `names` is empty
    /// (the common case), so a project with no conflicting consts is untouched.
    pub fn prune_exported(&mut self, names: &std::collections::BTreeSet<String>) {
        if names.is_empty() {
            return;
        }
        for m in self.modules.values_mut() {
            let all = std::mem::take(&mut m.exported).into_iter();
            (m.withheld, m.exported) = all.partition(|e| names.contains(e));
        }
    }

    /// True iff `symbol` is exported by the module at `import_path`.
    /// `import_path` is the dotted path from a `use a.b.c` (the
    /// `Node::Import.path` segments). Resolution is exact — no globs,
    /// no re-export chains (deliverable 2+).
    pub fn resolves(&self, import_path: &[String], symbol: &str) -> bool {
        self.get_import(import_path)
            .is_some_and(|m| m.exported.iter().any(|e| e == symbol))
    }

    /// True iff ANY module in the table exports `symbol` (any kind — fn,
    /// const, type, struct). Answers the bare cross-module resolvability
    /// question for the type-checker's undefined-reference pass; module
    /// functions/consts share one global link unit, so an exported name
    /// referenced from a sibling module is never genuinely-undefined.
    pub fn exports_symbol(&self, symbol: &str) -> bool {
        self.modules
            .values()
            .any(|m| m.exported.iter().any(|e| e == symbol))
    }

    /// Extern declarations with one signature across the table.
    /// Conflicting declarations omit the name. These are not ordinary MIND functions.
    /// Lowering uses the import-scoped active resolver instead of this global view.
    pub fn unique_exported_externs(&self) -> Vec<ExportedExtern> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        exported_extern::unique_consistent(keys.into_iter().filter_map(|key| {
            self.modules
                .get(key)
                .map(|module| module.exported_externs.as_slice())
        }))
    }

    /// RFC 0005 Phase B — look up an imported fn's signature by name,
    /// searching every module in the table. A name with more than one owner
    /// is ambiguous and returns `None`; callers must not select a hash-map
    /// iteration winner for a cross-module ABI. Returns `None` if the name
    /// resolves only to a struct / const / enum or to an `export { ... }`-
    /// block name without a captured signature.
    pub fn lookup_imported_fn(&self, name: &str) -> Option<&ExportedFn> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        let mut found = None;
        for key in keys {
            if let Some(m) = self.modules.get(key) {
                if let Some(f) = m.exported_fns.iter().find(|f| f.name == name) {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(f);
                }
            }
        }
        found
    }

    /// RFC 0012 §5.1 — every imported `pub fn` signature across the whole
    /// project, in deterministic (sorted-path, then declaration) order. The
    /// AST→IR lowering registers these into `IRModule::fn_signatures` so a
    /// cross-module `func.call` is typed against the callee's DECLARED param /
    /// return ABI (i64/i32/f32/f64/bool) instead of the legacy all-i64 default
    /// — the default was a silent-miscompile-or-loud-mlir-error for any
    /// non-i64-signatured imported callee (e.g. an f64 `scale`). Empty on the
    /// single-file / default-feature path (no project table), so that path is
    /// byte-identical.
    pub fn all_exported_fns(&self) -> Vec<&ExportedFn> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for key in keys {
            if let Some(m) = self.modules.get(key) {
                out.extend(m.exported_fns.iter());
            }
        }
        out
    }

    /// Borrow C declarations with their defining owner for import-scoped ABI selection.
    pub(crate) fn all_exported_extern_refs(&self) -> Vec<(&str, &ExportedExtern)> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for key in keys {
            if let Some(module) = self.modules.get(key) {
                out.extend(
                    module
                        .exported_externs
                        .iter()
                        .map(|ext| (key.as_str(), ext)),
                );
            }
        }
        out
    }

    /// Has a file of the program a function `name` with `params` parameters, public or not?
    #[cfg(feature = "std-surface")]
    pub(crate) fn program_has(&self, name: &str, params: usize) -> bool {
        let std = |path: &str| path.trim_start_matches("crate.").starts_with("std.");
        let mut files = self.modules.values().filter(|m| !std(&m.module_path));
        files.any(|m| (m.fn_params.get(name)).is_some_and(|f| f.0.len() == params))
    }

    /// The number of parameters of the function `name`, and whether an `impl` gives it. `None`
    /// when no module has it; no number when two modules give it other counts (the build
    /// refuses two functions of one name).
    pub(crate) fn fn_params(&self, name: &str) -> Option<(Option<usize>, bool)> {
        let mut all = self.modules.values().filter_map(|m| m.fn_params.get(name));
        let (first, of_impl) = all.next()?;
        let start = (Some(first.len()), of_impl.is_some());
        Some(all.fold(start, |(count, any), (other, one)| {
            (count.filter(|c| *c == other.len()), any || one.is_some())
        }))
    }

    /// Borrow every typed function candidate with its defining owner.  The
    /// active project resolver uses this form while the table is installed;
    /// cloning a whole `ModuleTable` or each candidate would make every
    /// visible-signature query scale with the complete project payload.
    pub(crate) fn exported_fn_candidate_refs(&self, name: &str) -> Vec<(&str, &ExportedFn)> {
        let owners = self.modules.defining(name).iter();
        owners
            .filter_map(|(key, at)| {
                let function = self.modules.get(key)?.exported_fns.get(*at)?;
                Some((key.as_str(), function))
            })
            .collect()
    }

    /// Borrow all typed functions in deterministic owner/declaration order.
    pub(crate) fn all_exported_fn_refs(&self) -> Vec<(&str, &ExportedFn)> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for key in keys {
            if let Some(module) = self.modules.get(key) {
                out.extend(
                    module
                        .exported_fns
                        .iter()
                        .map(|function| (key.as_str(), function)),
                );
            }
        }
        out
    }

    /// Borrow every owner that exports a value/type name.  This is the
    /// allocation-light counterpart used by the active resolver.
    pub(crate) fn exported_symbol_candidate_refs(&self, name: &str) -> Vec<&str> {
        let owners = self.modules.exporting(name).iter();
        owners.map(String::as_str).collect()
    }

    /// Borrow every exported value/type name with its defining owner in one
    /// deterministic pass. The active resolver uses this to build the whole
    /// visible symbol set without rescanning every module for each name.
    pub(crate) fn all_exported_symbol_refs(&self) -> Vec<(&str, &str)> {
        let mut keys: Vec<&String> = self.modules.keys().collect();
        keys.sort();
        let mut out = Vec::new();
        for key in keys {
            if let Some(module) = self.modules.get(key) {
                out.extend(
                    module
                        .exported
                        .iter()
                        .map(|name| (key.as_str(), name.as_str())),
                );
            }
        }
        out
    }
}

// The module-key rule is owned by `sources`: the project source set is an
// import closure over these keys, so it must exist without this feature.
pub use super::sources::{RESERVED_ROOT_STEMS, is_reserved_root_stem, module_path_of};

/// The declared types of `fd`, under the name `name`.
pub(super) fn signature(name: String, fd: &FnDefData, aliases: &LocalTypeAliases) -> ExportedFn {
    ExportedFn {
        name,
        type_params: fd.type_params.clone(),
        param_types: fd.params.iter().map(|p| aliases.resolve(&p.ty)).collect(),
        param_names: fd.params.iter().map(|p| p.name.clone()).collect(),
        ret_type: fd.ret_type.as_ref().map(|ty| aliases.resolve(ty)),
        read_only_params: crate::string_reads::read_only_params(fd),
    }
}

/// Collect a module's exported names from its parsed AST.
///
/// Resolution order (RFC 0005 Phase 2 ergonomics):
///   1. If the module declares one or more `export { ... }` blocks,
///      those names are the exported surface — this is the explicit,
///      pre-existing contract (RFC 0002).
///   2. Otherwise, every top-level `Node::FnDef` and `Node::Struct`
///      name is auto-exported.  This is what lets `std/*.mind` files
///      compose into the `use std.vec` surface without a per-file
///      `export` block — the parser strips `pub` to a no-op already
///      (`src/parser/mod.rs:736`), so a `pub fn`-only file would
///      otherwise have an empty exported surface.
///
/// Deterministic (sorted, deduped) in both branches.
///
/// The `module NAME { ... }` block form (used by whole-file `module` modules)
/// parses to a transparent top-level `Node::Block` whose `stmts` are the real
/// module items (`export` / `FnDef` / `StructDef` …). Flatten those blocks
/// first — mirroring `resolve::collect_decl_names` — so a block-wrapped
/// module's exports are collected rather than silently dropped (which left its
/// public surface EMPTY and every cross-module call to it unresolved → E2003).
pub fn collect_module_exports(module_path: &str, ast: &Module) -> ModuleExports {
    // Flatten transparent `module { ... }` blocks into one item list.
    let mut items: Vec<&Node> = Vec::new();
    fn flatten<'a>(src: &'a [Node], out: &mut Vec<&'a Node>) {
        for item in src {
            match item {
                Node::Block { stmts, .. } => flatten(stmts, out),
                other => out.push(other),
            }
        }
    }
    flatten(&ast.items, &mut items);
    // Exported signatures retain the defining module's structural types.
    // Resolve aliases here, while their owner scope is available, so a
    // consumer cannot mistake `Items` for an unknown scalar annotation.
    let aliases = LocalTypeAliases::new(&ast.items);

    let mut exported: Vec<String> = Vec::new();
    let mut exported_externs: Vec<ExportedExtern> = Vec::new();
    let (mut exported_fns, mut kept_methods): (Vec<ExportedFn>, _) = (Vec::new(), Vec::new());
    let mut unexported_fns: Vec<String> = Vec::new();
    let mut unshown: Vec<String> = Vec::new();
    let mut has_explicit_export = false;
    for item in &items {
        if let Node::Export { names, .. } = item {
            has_explicit_export = true;
            exported.extend(names.iter().cloned());
        }
    }
    if has_explicit_export {
        // An `export { ... }` block declares NAMES only. Capture the full signature for each one
        // that is a module-local `fn`, so that `cm_lookup_fn` (call-site arity/type check and
        // resolver `call_resolvable`) sees it, as the auto-export path below does.
        let exported_set: std::collections::BTreeSet<&String> = exported.iter().collect();
        for item in &items {
            match item {
                Node::FnDef(fd, _) => {
                    if exported_set.contains(&fd.name) {
                        exported_fns.push(signature(fd.name.clone(), fd, &aliases));
                    } else {
                        unexported_fns.push(fd.name.clone());
                    }
                }
                Node::ExternBlock {
                    callconv,
                    binding,
                    fns,
                    ..
                } => {
                    for function in fns {
                        if exported_set.contains(&function.name) {
                            exported_extern::remember(
                                &mut exported_externs,
                                &aliases,
                                (*callconv, binding),
                                function,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
    } else {
        for item in &items {
            match item {
                Node::FnDef(fd, _) if !fd.is_pub && in_no_build(module_path, &fd.name) => {}
                Node::FnDef(fd, _) => {
                    unshown.extend((!fd.is_pub).then(|| fd.name.clone()));
                    exported.push(fd.name.clone());
                    exported_fns.push(signature(fd.name.clone(), fd, &aliases));
                }
                Node::StructDef { name, .. } => exported.push(name.clone()),
                // A sibling reads a constant by its BARE name, so the name must be exported. Its
                // VALUE is in the project const table (`build_project_consts`). The other items
                // have no value there: enums and types resolve through their own registry.
                Node::Const { name, .. } => {
                    unshown.extend((!ast.spelling.is_pub(item)).then(|| name.clone()));
                    exported.push(name.clone());
                }
                Node::ExternBlock {
                    callconv,
                    binding,
                    fns,
                    ..
                } => {
                    for function in fns {
                        if !exported.iter().any(|name| name == &function.name) {
                            exported.push(function.name.clone());
                        }
                        exported_extern::remember(
                            &mut exported_externs,
                            &aliases,
                            (*callconv, binding),
                            function,
                        );
                    }
                }
                _ => {}
            }
        }
    }
    let named = |fd: &FnDefData| fd.params.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
    let mut fn_params = BTreeMap::new();
    for item in &items {
        if let Node::FnDef(fd, _) = item {
            fn_params.insert(fd.name.clone(), (named(fd), None));
        }
    }
    // A method of an impl is the function that `desugar_traits` makes of it.
    for item in &items {
        if let Node::ImplBlock {
            type_name, methods, ..
        } = item
        {
            // The list names what this file declares: it says nothing about the methods that an
            // `impl` gives to a type of std or of another file.
            let is_left_out = has_explicit_export && !exported.contains(type_name);
            let is_kept = is_left_out && foreign_aliases::declares_type(&items, type_name);
            let (given, kept) = (&mut exported_fns, &mut kept_methods);
            let list = if is_kept { kept } else { given };
            for method in methods {
                if let Node::FnDef(fd, _) = method {
                    let name = format!("{}_{}", type_name.to_lowercase(), fd.name);
                    let of = Some(type_name.clone());
                    fn_params.insert(name.clone(), (named(fd), of));
                    list.push(signature(name, fd, &aliases));
                }
            }
        }
    }
    if module_path.starts_with("std.") {
        // `STRING_READS` answers for them, and the loader reads no body of them.
        for function in &mut exported_fns {
            function.read_only_params.clear();
        }
    }
    exported.sort();
    exported.dedup();
    // The order of the files decides nothing: sorted as `exported` is.
    exported_fns.sort_by(|a, b| a.name.cmp(&b.name));
    // A MIND function and an extern of one name are not one ABI: the extern record goes.
    exported_externs.retain(|ext| exported_fns.iter().all(|fun| fun.name != ext.name));
    exported_externs.sort_by(|a, b| a.name.cmp(&b.name));
    let mut exported_enums = collect_module_enums(ast);
    if has_explicit_export {
        exported_enums.retain(|decl| exported.iter().any(|name| name == &decl.name));
    }
    let list = has_explicit_export.then_some(exported.as_slice());
    let marked = items.iter().filter_map(|item| match item {
        Node::FnDef(fd, _) if fd.attrs.iter().any(|a| a.marks_deterministic()) => {
            Some(fd.name.clone())
        }
        _ => None,
    });
    ModuleExports {
        declared: declared_names(&items),
        marked: marked.collect(),
        module_path: module_path.to_string(),
        names: members::Names::of(module_path, &items, list),
        exported,
        exported_fns,
        kept_methods,
        exported_externs,
        withheld: Vec::new(),
        exported_enums,
        #[cfg(feature = "std-surface")]
        units: units::of(module_path, ast),
        #[cfg(not(feature = "std-surface"))]
        units: Vec::new(),
        unexported_fns,
        unshown,
        fn_params,
    }
}

/// The names of [`ModuleExports::declared`].
fn declared_names(items: &[&Node]) -> Vec<String> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Node::FnDef(fd, _) => out.push(fd.name.clone()),
            Node::Const { name, .. }
            | Node::ExternConst { name, .. }
            | Node::Let { name, .. }
            | Node::StructDef { name, .. }
            | Node::TypeAlias { name, .. }
            | Node::TraitDef { name, .. } => out.push(name.clone()),
            Node::EnumDef { name, variants, .. } => {
                out.push(name.clone());
                out.extend(variants.iter().map(|variant| variant.name.clone()));
            }
            Node::ExternBlock { fns, .. } => out.extend(fns.iter().map(|f| f.name.clone())),
            _ => {}
        }
    }
    out
}

/// Collect all module-level enum declarations as type-only export metadata.
/// Transparent `module { ... }` blocks are flattened using the same traversal
/// as value exports, keeping this the single AST→module-enum metadata source.
pub fn collect_module_enums(ast: &Module) -> Vec<ExportedEnum> {
    let mut enums = Vec::new();
    let mut pending: Vec<&Node> = ast.items.iter().rev().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
            Node::EnumDef { name, variants, .. } => enums.push(ExportedEnum {
                name: name.clone(),
                variants: variants
                    .iter()
                    .map(|v| ExportedEnumVariant {
                        name: v.name.clone(),
                        payload: v.payload.clone(),
                        field_names: v.field_names.clone(),
                        number: v.number,
                    })
                    .collect(),
            }),
            _ => {}
        }
    }
    enums.sort_by(|a, b| a.name.cmp(&b.name));
    enums
}

/// Build a `ModuleTable` from `(module_path, parsed AST)` pairs. Pure;
/// no I/O. The project loader supplies the pairs in a deterministic
/// (sorted by path) order.
pub fn build_module_table(parsed: &[(String, &Module)]) -> ModuleTable {
    let mut table = table_of_names(parsed);
    close(&mut table, parsed);
    table
}

/// The table for a question that asks for names and imports alone. A signature in it names a type as
/// its file does, and no function has a mark: both are the work of [`close`], which reads each body.
pub(crate) fn table_of_names(parsed: &[(String, &Module)]) -> ModuleTable {
    let mut table = ModuleTable::new();
    for (path, ast) in parsed {
        table.insert(collect_module_exports(path, ast));
    }
    table
}

/// [`build_module_table`] of trees that are shared: what a module exports is made one time.
pub(crate) fn build_shared_table<M: Tree>(parsed: &[(String, M)]) -> ModuleTable {
    let mut table = ModuleTable::new();
    for (path, tree) in parsed {
        table.modules.insert(path.clone(), tree.exports(path));
    }
    let trees = parsed
        .iter()
        .map(|(path, tree)| (path.clone(), tree.borrow()));
    let trees: Vec<(String, &Module)> = trees.collect();
    close(&mut table, &trees);
    table
}

/// The names that a module of `table` writes and another one declares.
fn close(table: &mut ModuleTable, parsed: &[(String, &Module)]) {
    foreign_aliases::resolve(table, parsed);
    #[cfg(feature = "std-surface")]
    units::close(table, parsed);
}

#[cfg(test)]
mod tests;
