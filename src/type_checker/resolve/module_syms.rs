// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The module-level names that a function body is resolved against.

use std::cell::OnceCell;
use std::collections::HashSet;
use std::ops::Deref;
use std::rc::Rc;

use super::{BARE_BUILTINS, FxMap, FxSet, bare_variants, collect_decl_names_into, fn_values};
use super::{Resolver, Scopes, SelfHostOnlyCall, Unresolved, closure_names};
use super::{module_lets, scopes::Binding, std_names};
use crate::ast::{Module, Node, Span};
use crate::type_checker::TypeEnv;

/// The type env of a caller that knows names only.
#[cfg(feature = "std-surface")]
pub(crate) fn around(names: impl Iterator<Item = String>) -> TypeEnv {
    names
        .map(|name| (name, crate::type_checker::ValueType::ScalarI64))
        .collect()
}

/// The functions of `module` with the names that each body is resolved against. The names are
/// those of the whole module, so they are made at its first function and read by all of them.
pub(crate) struct Bodies<'m> {
    module: &'m Module,
    names: OnceCell<ModuleNames>,
}

impl<'m> Bodies<'m> {
    pub(crate) fn of(module: &'m Module) -> Self {
        let names = OnceCell::new();
        Self { module, names }
    }

    /// Resolve undefined references inside one fn body. `param_names` are pre-bound into the base
    /// frame; `injected` is the type env around the body: the names of the module and the
    /// cross-module symbols merged into it. Returns the genuinely-unresolved references alongside
    /// advisory self-host-only-intrinsic call sites (see `SelfHostOnlyCall`) — the latter never
    /// blocks `mindc check` — and the positions of the calls of the io functions (see `io_calls`).
    pub(crate) fn resolve(
        &self,
        body: &[Node],
        param_names: &[String],
        injected: &TypeEnv,
    ) -> (Vec<Unresolved>, Vec<SelfHostOnlyCall>, HashSet<Span>) {
        let syms = ModuleSyms {
            own: self.names.get_or_init(|| ModuleNames::of(self.module)),
            injected,
        };
        let mut scopes = Scopes::new();
        for p in param_names {
            scopes.bind(p);
        }
        for name in closure_names::refused_captures(self.module, param_names) {
            scopes.bind_as(name, Binding::Refused);
        }
        let mut resolver = Resolver {
            module: self.module,
            syms: &syms,
            scopes,
            out: Vec::new(),
            self_host_only: Vec::new(),
            io_calls: HashSet::new(),
            qualified: &self.module.spelling.call_qualifiers,
        };
        resolver.walk_block(body);
        (resolver.out, resolver.self_host_only, resolver.io_calls)
    }
}

/// The names that one body sees outside of it.
pub(super) struct ModuleSyms<'a> {
    own: &'a ModuleNames,
    injected: &'a TypeEnv,
}

impl Deref for ModuleSyms<'_> {
    type Target = ModuleNames;

    fn deref(&self) -> &ModuleNames {
        self.own
    }
}

/// The module-level resolution context, built once per module.
pub(super) struct ModuleNames {
    /// All names resolvable without a local binding: module fns/consts, struct/enum/type-alias names
    /// and in-file extern fn names.
    names: FxSet,
    /// Names of a module `let`: no function sees them (see `module_lets`).
    pub(super) lets: FxSet,
    /// Locally-declared enums: enum name -> its declared variant-name set. Used
    /// ONLY to validate a qualified `Enum::Variant` value/constructor path whose
    /// head is one of THESE enums; a head not in this map (imported enum,
    /// associated fn on a struct, cross-module type) is deferred as before.
    pub(super) enums: FxMap<FxSet>,
    /// Module-level declaration names that are NOT functions and NOT callable
    /// constructors — const / extern-const / module-`let` / struct / enum-TYPE /
    /// type-alias names, minus any name that also has a function definition.
    /// A call whose callee resolves only to one of these targets a data/global
    /// symbol; see `is_module_non_fn_call`.
    ///
    /// Membership-only (`contains` / `retain`), never iterated in a way that
    /// reaches emitted output or diagnostic order, so an `FxSet` (matching the
    /// `names`/`enums` siblings) is byte-neutral and drops the per-`contains`
    /// O(log n) BTree string-compare to O(1).
    pub(super) non_fn_decls: FxSet,
    /// Module-level names declared ONLY as functions (see `fn_values`).
    pub(super) fns: FxSet,
    /// Function-only names, and value names, of the non-implicit std modules
    /// this module imports (see `std_names`); a value there hides an implicit
    /// std function of the same name.
    pub(super) std_fns: FxSet,
    pub(super) std_values: FxSet,
    /// The variant names that the file sees (see `bare_variants`).
    pub(super) variants: Rc<bare_variants::Variants>,
}

impl ModuleSyms<'_> {
    /// Is `name` one of the module or of the type env?
    pub(super) fn knows(&self, name: &str) -> bool {
        self.names.contains(name) || self.injected.contains_key(name)
    }

    pub(super) fn known(&self) -> impl Iterator<Item = &str> {
        let names = self.names.iter().chain(self.injected.keys());
        names.map(String::as_str)
    }

    /// A name is module-resolvable iff it is a per-module declaration/import name
    /// OR a std-surface export. The std set is checked separately (not copied
    /// into `names`) so building `ModuleNames` stays O(module decls), not
    /// O(module decls + whole std surface), on every recursive check call.
    pub(super) fn name_resolvable(&self, name: &str) -> bool {
        !self.lets.contains(name)
            && !self.variants.undecided(name)
            && (self.knows(name) || std_names::implicit().names.names.contains(name))
    }
}

/// Collect every locally-declared enum's variant-name set, recursing into the
/// `Block` that a `module NAME { ... }` body unwraps into. Mirrors
/// `collect_decl_names`'s recursion so an enum declared inside a `module { }`
/// block is registered too. Pure metadata — never resolves imports.
pub(super) fn collect_enum_variants(module: &Module, out: &mut FxMap<FxSet>) {
    for item in &module.items {
        match item {
            Node::EnumDef { name, variants, .. } => {
                let set = out.entry(name.clone()).or_default();
                for v in variants {
                    set.insert(v.name.clone());
                }
            }
            Node::Block { stmts, .. } => {
                let inner = Module {
                    items: stmts.clone(),
                    spelling: Default::default(),
                };
                collect_enum_variants(&inner, out);
            }
            _ => {}
        }
    }
}

/// Collect the module-level declaration names that are NOT functions and NOT
/// callable constructors — const / extern-const / module-`let` / struct /
/// enum-TYPE / type-alias names. A call whose callee resolves ONLY to one of
/// these (and to nothing emittable as a function) targets a data/global symbol;
/// the lowerer would synthesise `func.call @<name>` against a non-callable
/// global, and `--emit-shared` then yields an undefined/non-callable `.so` —
/// the exact E2012 broken-artifact class. Enum VARIANT names (bare + qualified)
/// are deliberately EXCLUDED: they are valid unit/payload constructors
/// (`Some(x)`, `Ok(v)`, `Color::Red`). Function and extern-function names are
/// recorded in `fns` so a name that also has a function definition is never
/// treated as a non-function (defensive against a same-name redeclaration).
/// Recurses into `module { }` blocks exactly like `collect_decl_names`.
pub(super) fn collect_non_fn_decl_names(module: &Module, out: &mut FxSet, fns: &mut FxSet) {
    for item in &module.items {
        match item {
            Node::FnDef(fd, _) => {
                fns.insert(fd.name.clone());
            }
            Node::ExternBlock { fns: efns, .. } => {
                for efn in efns {
                    fns.insert(efn.name.clone());
                }
            }
            Node::Const { name, .. }
            | Node::ExternConst { name, .. }
            | Node::Let { name, .. }
            | Node::StructDef { name, .. }
            | Node::TypeAlias { name, .. }
            | Node::EnumDef { name, .. } => {
                out.insert(name.clone());
            }
            Node::Block { stmts, .. } => {
                let inner = Module {
                    items: stmts.clone(),
                    spelling: Default::default(),
                };
                collect_non_fn_decl_names(&inner, out, fns);
            }
            _ => {}
        }
    }
}

impl ModuleNames {
    /// Collect the module-level resolvable-name set. The type env around a body carries any symbol
    /// names the cross-module resolver already merged into it (so a populated project table
    /// resolves imports precisely). On top of that we resolve `import std.X` against the bundled
    /// stdlib registry so the single-file path knows the std-surface API; a non-std import whose
    /// symbols cannot be enumerated here suppresses undefined-CALL reports only — bare undefined
    /// variables are still reported, since imports bring fns/types, never vars.
    fn of(module: &Module) -> Self {
        #[cfg(test)]
        tests::MADE.with(|made| made.set(made.get() + 1));
        debug_assert!(
            BARE_BUILTINS.windows(2).all(|w| w[0] < w[1]),
            "BARE_BUILTINS must be sorted ascending and unique for binary_search"
        );
        let mut names = FxSet::default();
        collect_decl_names_into(module, &mut names);
        // Built-in Result/Option prelude: the bare variant names are always
        // resolvable (the compiler registers the enums in the lowering side-tables;
        // they have no source-level `EnumDef` to feed `collect_decl_names`). A user
        // module that defines its own `Result`/`Option` already adds these via
        // `collect_decl_names` — this only ever ADDS names, never removes.
        for v in ["Result", "Option", "Ok", "Err", "Some", "None"] {
            names.insert(v.to_string());
        }
        // The implicit std surface is the language standard library: its public
        // names are always resolvable. Those std modules reference each other
        // WITHOUT explicit imports (e.g. std/io.mind calls std.string's
        // `string_push_byte` with no import line), and such a std-surface function
        // is never a *genuinely-undefined* reference. (Whether a user module should
        // be forced to `import std.X` before calling it is a separate "missing
        // import" lint, not the undefined-reference question issue #23 owns.) Any
        // other bundled module's names come in through its import (`std_names`).
        //
        // The implicit name set is CONSTANT across the compile, so it is NOT copied
        // into this per-module `names` — that copy was O(items x std_names), the
        // dominant cost of `mindc check main.mind`. It is checked separately via
        // `std_names::implicit()` in `name_resolvable` and the `suggest` chain.
        let mut enums: FxMap<FxSet> = FxMap::default();
        collect_enum_variants(module, &mut enums);
        // Module-level non-function decls, used to reject a call whose callee names a
        // data/global symbol (const/let/struct/enum-type/type-alias) rather than a
        // function. Function names are collected alongside and subtracted so a name
        // that also has a `fn` definition is never treated as a non-function.
        let mut non_fn_decls: FxSet = FxSet::default();
        let mut fn_decls: FxSet = FxSet::default();
        collect_non_fn_decl_names(module, &mut non_fn_decls, &mut fn_decls);
        let fns = fn_values::only_fns(&fn_decls, &non_fn_decls);
        non_fn_decls.retain(|n| !fn_decls.contains(n));
        // A non-implicit std module this file imports adds its names here; it
        // is small, unlike the implicit surface, which is checked in place.
        let (std_fns, std_values) = match &*std_names::visible(module) {
            Some(std) => {
                names.extend(std.names.iter().cloned());
                std.fns_and_values()
            }
            None => Default::default(),
        };
        let mut lets = module_lets::current();
        lets.retain(|n| !fn_decls.contains(n));
        Self {
            names,
            lets,
            enums,
            non_fn_decls,
            fns,
            std_fns,
            std_values,
            variants: bare_variants::current(),
        }
    }
}

#[cfg(test)]
mod tests;
