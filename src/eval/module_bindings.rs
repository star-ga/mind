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

//! Lexical module identity for the tree evaluator's linked test modules.

use std::borrow::Borrow;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
#[cfg(any(feature = "cross-module-imports", test))]
use std::collections::HashSet;
use std::hash::Hash;
use std::rc::Rc;

use crate::ast::Span;

use super::interp_mem::is_memory_intrinsic;
use super::{EvalError, UserFn, fn_table_lookup};

const OWNER_PREFIX: &str = "\0mind-eval-owner\0";

pub(crate) fn owned_symbol(owner: &str, name: &str) -> String {
    // Written for each call of a test: `format!` costs more than the lookup behind it.
    let mut symbol = String::with_capacity(OWNER_PREFIX.len() + owner.len() + 1 + name.len());
    for part in [OWNER_PREFIX, owner, "\0", name] {
        symbol.push_str(part);
    }
    symbol
}

pub(super) fn symbol_owner(name: &str) -> Option<&str> {
    name.strip_prefix(OWNER_PREFIX)
        .and_then(|rest| rest.split_once('\0'))
        .map(|(owner, _)| owner)
}

/// The owner-scoped symbol `fd` forwards to, when `fd` is a forwarder the
/// test merge builds: its whole body calls one owner-scoped symbol with its
/// own parameters, in order, and returns the result.
#[cfg(feature = "std-surface")]
pub(super) fn forwarder_target(fd: &crate::ast::FnDefData) -> Option<&str> {
    use crate::ast::{Literal, Node};
    let call = match fd.body.as_slice() {
        [
            Node::Return {
                value: Some(value), ..
            },
        ] => value.as_ref(),
        [call] => call,
        _ => return None,
    };
    let Node::Call { callee, args, .. } = call else {
        return None;
    };
    let passes_params = args.len() == fd.params.len()
        && args.iter().zip(&fd.params).all(
            |(arg, param)| matches!(arg, Node::Lit(Literal::Ident(name), _) if *name == param.name),
        );
    (passes_params && symbol_owner(callee).is_some()).then_some(callee.as_str())
}

pub(super) fn symbol_display_name(name: &str) -> &str {
    name.strip_prefix(OWNER_PREFIX)
        .and_then(|rest| rest.split_once('\0'))
        .map_or(name, |(_, symbol)| symbol)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindingKind {
    Call,
    Value,
}

/// What each name of an owner means. The evaluator asks for every call and every name that it
/// reads, so the owner is the key of its own table and no lookup copies it.
type ByOwner<K, V> = HashMap<String, HashMap<K, V>>;

#[derive(Clone, Default)]
pub(crate) struct Bindings {
    calls: ByOwner<Span, String>,
    values: ByOwner<Span, String>,
    /// Bare (unqualified) calls a module may make into the exported functions
    /// of the sibling modules it imports, by owner and name. `None`
    /// records an ambiguity: two imported siblings export the same name.
    imported_calls: ByOwner<String, Option<String>>,
    /// Bare (unqualified) constants a module may reference from the exported
    /// constants of the sibling modules it imports, by owner and name.
    /// `None` records an ambiguity: two imported siblings export the same name.
    imported_values: ByOwner<String, Option<String>>,
    /// Keys of `imported_calls` whose current binding came from a bundled
    /// `std` export. A later source-module export replaces such a binding
    /// instead of ambiguifying with it: a `std` export is lower priority than
    /// any project module, in either import order.
    #[cfg(any(feature = "cross-module-imports", test))]
    std_imported_calls: HashSet<(String, String)>,
    /// Does `imported_calls` have the name of a memory intrinsic?
    memory_names: bool,
}

impl Bindings {
    #[cfg(any(feature = "cross-module-imports", test))]
    pub(crate) fn insert(
        &mut self,
        owner: &str,
        span: Span,
        kind: BindingKind,
        target_owner: &str,
        symbol: &str,
    ) {
        let bound = match kind {
            BindingKind::Call => &mut self.calls,
            BindingKind::Value => &mut self.values,
        };
        let of_owner = bound.entry(owner.to_string()).or_default();
        of_owner.insert(span, owned_symbol(target_owner, symbol));
    }

    /// Record that `owner` imports `target_owner`, which exports `symbol`, so
    /// a bare `symbol(..)` call in `owner` reaches it. A second, different
    /// exporter of the same name makes the bare call ambiguous. A binding
    /// currently held by a bundled `std` export is replaced rather than
    /// ambiguified: `std` is lower priority than any project module.
    #[cfg(any(feature = "cross-module-imports", test))]
    pub(crate) fn insert_imported_call(&mut self, owner: &str, target_owner: &str, symbol: &str) {
        self.memory_names |= is_memory_intrinsic(symbol);
        let target = owned_symbol(target_owner, symbol);
        let of_owner = self.imported_calls.entry(owner.to_string()).or_default();
        let key = (owner.to_string(), symbol.to_string());
        if self.std_imported_calls.remove(&key) {
            of_owner.insert(key.1, Some(target));
            return;
        }
        of_owner
            .entry(key.1)
            .and_modify(|slot| {
                if slot.as_deref() != Some(target.as_str()) {
                    *slot = None;
                }
            })
            .or_insert(Some(target));
    }

    /// Record that `owner` imports `target_owner`, which exports the constant
    /// `symbol`, so a bare `symbol` reference in `owner` reaches it. A second,
    /// different exporter of the same name makes the bare reference ambiguous.
    #[cfg(any(feature = "cross-module-imports", test))]
    pub(crate) fn insert_imported_value(&mut self, owner: &str, target_owner: &str, symbol: &str) {
        let target = owned_symbol(target_owner, symbol);
        let of_owner = self.imported_values.entry(owner.to_string()).or_default();
        of_owner
            .entry(symbol.to_string())
            .and_modify(|slot| {
                if slot.as_deref() != Some(target.as_str()) {
                    *slot = None;
                }
            })
            .or_insert(Some(target));
    }

    /// Lower-priority variant of [`Self::insert_imported_call`] used for
    /// bundled `std` exports: a name already bound (the owner's own
    /// declaration or a sibling's export) keeps its binding, so a std export
    /// can never steal or ambiguify a source-resolved callee. The binding is
    /// recorded as `std`-held so a LATER sibling export replaces it.
    #[cfg(any(feature = "cross-module-imports", test))]
    pub(crate) fn insert_std_imported_call(
        &mut self,
        owner: &str,
        target_owner: &str,
        symbol: &str,
    ) {
        self.memory_names |= is_memory_intrinsic(symbol);
        let of_owner = self.imported_calls.entry(owner.to_string()).or_default();
        if of_owner.contains_key(symbol) {
            return;
        }
        of_owner.insert(symbol.to_string(), Some(owned_symbol(target_owner, symbol)));
        self.std_imported_calls
            .insert((owner.to_string(), symbol.to_string()));
    }
}

/// Resolution of a bare call through the current owner's imports.
pub(super) enum ImportedCall {
    /// No imported sibling exports this name.
    None,
    /// Exactly one imported sibling exports it.
    Unique(String),
    /// More than one imported sibling exports it.
    Ambiguous,
}

impl ImportedCall {
    fn of(found: Option<Option<String>>) -> Self {
        match found {
            None => ImportedCall::None,
            Some(Some(target)) => ImportedCall::Unique(target),
            Some(None) => ImportedCall::Ambiguous,
        }
    }
}

pub(super) fn imported_call(name: &str) -> ImportedCall {
    ImportedCall::of(of_current_owner(|all| &all.imported_calls, name))
}

/// Resolution of a bare constant through the current owner's imports.
pub(super) fn imported_value(name: &str) -> ImportedCall {
    ImportedCall::of(of_current_owner(|all| &all.imported_values, name))
}

/// Candidate `CONST_TABLE` keys for a bare constant, in the order the type
/// checker resolves it: the owner's own qualified key first, then the unique
/// export of one of the owner's imports, then the bare key (the single-
/// translation-unit table). A local definition shadows imported definitions,
/// even when two imports export the same name (owner-first, mirroring
/// `owner_scoped_fn`). When two imports export the name and the owner does
/// NOT define it, the returned key list carries only the owner key and the
/// second element is the refusal the caller must surface if no key resolves —
/// never resolved to either exporter, never falling through to the bare key.
pub(super) fn const_lookup_keys(name: &str) -> (Vec<String>, Option<EvalError>) {
    let mut keys = Vec::with_capacity(3);
    keys.extend(symbol_of_current_owner(name));
    match imported_value(name) {
        ImportedCall::None => {
            keys.push(name.to_string());
            (keys, None)
        }
        ImportedCall::Unique(target) => {
            keys.push(target);
            keys.push(name.to_string());
            (keys, None)
        }
        ImportedCall::Ambiguous => (
            keys,
            Some(EvalError::UnsupportedMsg(format!(
                "imported constant `{name}` is ambiguous: more than one imported module exports it"
            ))),
        ),
    }
}

/// Resolve a bare `callee` in the current owner's scope, in the order the type
/// checker resolves it: the owner's own definition first, then the unique
/// export of one of the owner's imports. A name exported by two imports is an
/// ambiguity and is refused, never resolved to either exporter.
pub(super) fn owner_scoped_fn(callee: &str) -> Result<Option<Rc<UserFn>>, EvalError> {
    let Some(own) = symbol_of_current_owner(callee) else {
        return Ok(None);
    };
    if let Some(local) = fn_table_lookup(&own) {
        return Ok(Some(local));
    }
    match imported_call(callee) {
        ImportedCall::Unique(target) => Ok(fn_table_lookup(&target)),
        ImportedCall::Ambiguous => Err(EvalError::UnsupportedMsg(format!(
            "call to `{callee}` is ambiguous: more than one imported module exports it"
        ))),
        ImportedCall::None => Ok(None),
    }
}

thread_local! {
    static BINDINGS: RefCell<Bindings> = RefCell::new(Bindings::default());
    static OWNER: RefCell<Option<String>> = const { RefCell::new(None) };
    /// Does a function of the installed table have the name of a memory intrinsic?
    static MEMORY_FNS: Cell<bool> = const { Cell::new(false) };
}

/// Another function table is installed, with these symbols.
pub(super) fn installed<'a>(mut symbols: impl Iterator<Item = &'a String>) {
    let found = symbols.any(|symbol| is_memory_intrinsic(symbol_display_name(symbol)));
    MEMORY_FNS.with(|fns| fns.set(found));
}

/// Is `callee` a memory intrinsic that no module defines or imports as a function of its own? The
/// check refuses such a function (E2023), and most calls of a hash or a cipher are loads and
/// stores: they ask no table by name.
pub(super) fn is_only_memory(callee: &str) -> bool {
    is_memory_intrinsic(callee)
        && !MEMORY_FNS.with(Cell::get)
        && !BINDINGS.with(|bindings| bindings.borrow().memory_names)
}

pub(super) fn current_owner() -> Option<String> {
    OWNER.with(|owner| owner.borrow().clone())
}

/// `name` as a symbol of the current owner.
fn symbol_of_current_owner(name: &str) -> Option<String> {
    OWNER.with(|owner| Some(owned_symbol(owner.borrow().as_deref()?, name)))
}

/// What `table` has for `key` of the current owner.
fn of_current_owner<K, Q, V>(table: fn(&Bindings) -> &ByOwner<K, V>, key: &Q) -> Option<V>
where
    K: Borrow<Q> + Eq + Hash,
    Q: Eq + Hash + ?Sized,
    V: Clone,
{
    BINDINGS.with(|bindings| {
        let bindings = bindings.borrow();
        let table = table(&bindings);
        // Most programs have no qualified name, and then no owner is looked up.
        if table.is_empty() {
            return None;
        }
        let of_owner = OWNER.with(|owner| table.get(owner.borrow().as_deref()?))?;
        of_owner.get(key).cloned()
    })
}

pub(super) fn bound_symbol(span: Span, kind: BindingKind) -> Option<String> {
    let table: fn(&Bindings) -> &ByOwner<Span, String> = match kind {
        BindingKind::Call => |all| &all.calls,
        BindingKind::Value => |all| &all.values,
    };
    of_current_owner(table, &span)
}

pub(crate) struct BindingsGuard {
    previous_bindings: Bindings,
    previous_owner: Option<String>,
}

impl BindingsGuard {
    pub(crate) fn install(bindings: Bindings, owner: Option<String>) -> Self {
        let previous_bindings =
            BINDINGS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), bindings));
        let previous_owner = OWNER.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), owner));
        Self {
            previous_bindings,
            previous_owner,
        }
    }
}

impl Drop for BindingsGuard {
    fn drop(&mut self) {
        BINDINGS.with(|slot| *slot.borrow_mut() = std::mem::take(&mut self.previous_bindings));
        OWNER.with(|slot| *slot.borrow_mut() = self.previous_owner.take());
    }
}

pub(super) struct OwnerGuard(Option<String>);

impl OwnerGuard {
    pub(super) fn enter(owner: Option<&str>) -> Self {
        let previous = OWNER
            .with(|slot| std::mem::replace(&mut *slot.borrow_mut(), owner.map(str::to_string)));
        Self(previous)
    }
}

impl Drop for OwnerGuard {
    fn drop(&mut self) {
        OWNER.with(|slot| *slot.borrow_mut() = self.0.take());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binding_key_includes_owner_and_owner_guards_restore_on_unwind() {
        let span = Span::new(7, 11);
        let mut bindings = Bindings::default();
        bindings.insert("crate.a", span, BindingKind::Call, "crate.left", "value");
        bindings.insert("crate.b", span, BindingKind::Call, "crate.right", "value");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert_eq!(
            bound_symbol(span, BindingKind::Call),
            Some(owned_symbol("crate.left", "value"))
        );
        let binding_ok = std::cell::Cell::new(false);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _owner = OwnerGuard::enter(Some("crate.b"));
            binding_ok.set(
                bound_symbol(span, BindingKind::Call) == Some(owned_symbol("crate.right", "value")),
            );
            panic!("exercise unwind restoration");
        }));
        assert!(unwind.is_err(), "intentional unwind must propagate");
        assert!(
            binding_ok.get(),
            "binding must resolve to crate.right under crate.b"
        );
        assert_eq!(current_owner().as_deref(), Some("crate.a"));
    }

    #[test]
    fn bare_imported_values_are_owner_scoped_and_ambiguity_is_kept() {
        let mut bindings = Bindings::default();
        bindings.insert_imported_value("crate.a", "crate.left", "LIMIT");
        bindings.insert_imported_value("crate.a", "crate.left", "LIMIT");
        bindings.insert_imported_value("crate.b", "crate.left", "LIMIT");
        bindings.insert_imported_value("crate.b", "crate.right", "LIMIT");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert!(matches!(
            imported_value("LIMIT"),
            ImportedCall::Unique(target) if target == owned_symbol("crate.left", "LIMIT")
        ));
        assert!(matches!(imported_value("other"), ImportedCall::None));
        let (keys, ambiguity) = const_lookup_keys("LIMIT");
        assert!(
            ambiguity.is_none(),
            "unique import must not carry a refusal"
        );
        assert_eq!(keys[0], owned_symbol("crate.a", "LIMIT"));
        assert_eq!(keys[1], owned_symbol("crate.left", "LIMIT"));
        assert_eq!(keys[2], "LIMIT");
        let amb_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _owner = OwnerGuard::enter(Some("crate.b"));
            assert!(matches!(imported_value("LIMIT"), ImportedCall::Ambiguous));
            let (keys, ambiguity) = const_lookup_keys("LIMIT");
            assert!(
                ambiguity.is_some(),
                "ambiguous imports must carry a deferred refusal"
            );
            // Owner key is still queued first so the caller can resolve a
            // local definition before the refusal.
            assert_eq!(keys, vec![owned_symbol("crate.b", "LIMIT")]);
        }));
        assert!(
            amb_result.is_ok(),
            "ambiguity assertions must run to completion"
        );
    }

    #[test]
    fn const_lookup_keys_put_owner_first_and_defer_ambiguity() {
        let mut bindings = Bindings::default();
        bindings.insert_imported_value("crate.m", "crate.left", "K");
        bindings.insert_imported_value("crate.m", "crate.right", "K");
        let _bindings = BindingsGuard::install(bindings, Some("crate.m".into()));
        // Ambiguous imports: the owner key is queued first so a local
        // definition wins; the refusal is deferred to the caller.
        let (keys, ambiguity) = const_lookup_keys("K");
        assert_eq!(keys, vec![owned_symbol("crate.m", "K")]);
        assert!(ambiguity.is_some(), "no local definition: must refuse");
    }

    #[test]
    fn bare_imported_calls_are_owner_scoped_and_ambiguity_is_kept() {
        let mut bindings = Bindings::default();
        bindings.insert_imported_call("crate.a", "crate.left", "value");
        bindings.insert_imported_call("crate.a", "crate.left", "value");
        bindings.insert_imported_call("crate.b", "crate.left", "value");
        bindings.insert_imported_call("crate.b", "crate.right", "value");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert!(matches!(
            imported_call("value"),
            ImportedCall::Unique(target) if target == owned_symbol("crate.left", "value")
        ));
        assert!(matches!(imported_call("other"), ImportedCall::None));
        let _owner = OwnerGuard::enter(Some("crate.b"));
        assert!(matches!(imported_call("value"), ImportedCall::Ambiguous));
        let _none = OwnerGuard::enter(None);
        assert!(matches!(imported_call("value"), ImportedCall::None));
    }

    /// Mutant: `is_only_memory` without one of its two questions, and a function of a module with
    /// such a name is passed over.
    #[test]
    fn a_memory_intrinsic_asks_no_table_unless_a_module_has_its_name() {
        let load = "__mind_load_i64".to_string();
        installed([owned_symbol("crate.a", "load"), "f".to_string()].iter());
        let free = BindingsGuard::install(Bindings::default(), Some("crate.a".into()));
        assert!(is_only_memory(&load) && !is_only_memory("load"));

        installed([owned_symbol("crate.a", &load)].iter());
        assert!(!is_only_memory(&load), "a function of the table");
        installed([].iter());
        assert!(is_only_memory(&load));
        drop(free);

        for std in [false, true] {
            let mut bindings = Bindings::default();
            match std {
                true => bindings.insert_std_imported_call("crate.a", "std.b", &load),
                false => bindings.insert_imported_call("crate.a", "crate.b", &load),
            }
            let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
            assert!(!is_only_memory(&load), "an import, of std: {std}");
        }
    }

    #[test]
    fn std_imported_call_is_replaced_by_a_later_sibling_export() {
        let mut bindings = Bindings::default();
        bindings.insert_std_imported_call("crate.a", "std.sha256", "sha256");
        bindings.insert_imported_call("crate.a", "crate.left", "sha256");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert!(matches!(
            imported_call("sha256"),
            ImportedCall::Unique(target) if target == owned_symbol("crate.left", "sha256")
        ));
    }

    #[test]
    fn std_imported_call_never_steals_an_earlier_sibling_export() {
        let mut bindings = Bindings::default();
        bindings.insert_imported_call("crate.a", "crate.left", "sha256");
        bindings.insert_std_imported_call("crate.a", "std.sha256", "sha256");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert!(matches!(
            imported_call("sha256"),
            ImportedCall::Unique(target) if target == owned_symbol("crate.left", "sha256")
        ));
    }

    #[test]
    fn two_sibling_exports_over_a_std_binding_are_still_ambiguous() {
        let mut bindings = Bindings::default();
        bindings.insert_std_imported_call("crate.a", "std.sha256", "sha256");
        bindings.insert_imported_call("crate.a", "crate.left", "sha256");
        bindings.insert_imported_call("crate.a", "crate.right", "sha256");
        let _bindings = BindingsGuard::install(bindings, Some("crate.a".into()));
        assert!(matches!(imported_call("sha256"), ImportedCall::Ambiguous));
    }
}
