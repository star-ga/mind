// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Declared slots whose declaration a stored value no longer proves.
//!
//! `mindc check` accepts a value of another type in many slots: a string for
//! an `i64` parameter, result, field, payload, element or module binding, and
//! an integer for a `string` one. A declaration proves what its slot holds
//! only while the module stores nothing else there, so a walk records every
//! such store (see [`super::flows`]) and the next walk reads the slot as
//! [`Fact::MaybeStr`]: two of them compared are refused, never compiled to a
//! handle compare (false for equal text) or to a byte compare through an
//! integer that is not a string record.
//!
//! The null handle `0` is the one integer a `string` slot may hold: the
//! byte-wise comparison defines it as equal only to itself, and reads no
//! record through it.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Node};

use super::facts::{CLOSURE_RECORD, Env, Fact};
use super::kinds::Num;
use super::parts::is_unit;

/// Every declared slot of one module that a store contradicts.
#[derive(Clone, Debug, Default)]
pub(super) struct Contradicted {
    /// Local function → indices of parameters given a contradicting value.
    pub(super) params: BTreeMap<String, BTreeSet<usize>>,
    /// Local functions that return a value their result type does not hold,
    /// or a string with no declared result type.
    pub(super) returns: BTreeSet<String>,
    /// Struct (by [`struct_key`]) → fields given a contradicting value.
    pub(super) fields: BTreeMap<String, BTreeSet<String>>,
    /// Variant (`Enum::Variant`) → payload positions given one.
    pub(super) payloads: BTreeMap<String, BTreeSet<usize>>,
    /// Module-level `let` / `const` bindings assigned one.
    pub(super) globals: BTreeSet<String>,
    /// Element facts of collections given an element they do not hold (by
    /// index assignment or a `push` / `set` / `insert` / `add`), keyed by
    /// the element fact rather than by binding so an alias of the collection
    /// is covered too. [`Fact::Unknown`] stands for a collection whose
    /// element type is not known: every element read is then maybe a string.
    pub(super) elements: Vec<Fact>,
    /// Record types given to a callee whose body is not analysed here
    /// together with a string through a non-string parameter (the `Vec` of
    /// `vec_push(v, "abc")`).
    pub(super) escaped_records: BTreeSet<String>,
    /// A string was handed to such a callee with no record beside it (the
    /// address of `__mind_store_i64(p, s)`).
    pub(super) escaped_raw: bool,
    /// Local binding site (see [`super::facts::site`]) → the joined facts of
    /// the values assigned to it that do not keep its fact ([`Fact::MaybeStr`]
    /// for a declared binding an assignment contradicts). Sites are AST
    /// addresses of one module, so these never leave the module's analysis.
    pub(super) locals: BTreeMap<usize, Fact>,
    /// Local binding sites that get another array than one of literals; as `locals`.
    pub(super) moved: BTreeSet<usize>,
    /// Sites of locals without a written type that start as a collection of one; as `locals`.
    pub(super) typed_starts: BTreeSet<usize>,
    /// The stores into a local that starts as an enum value with parts: its site, the end of the
    /// store in the source, and whether that one surely runs and gives a number; as `locals`.
    pub(super) number_ways: BTreeSet<(usize, usize, bool)>,
    /// Sites of locals without a written type that start as the number 0; as `locals`.
    pub(super) zero_starts: BTreeSet<usize>,
    /// The names of a whole number out of a list of floats that also get another float: they are
    /// that float (`kinds::float_beside`).
    pub(super) float_stores: BTreeSet<usize>,
    /// Sites whose type is written only for what they are a part of: a store there only warns.
    pub(super) derived_starts: BTreeSet<usize>,
    /// What the walks see where no declaration gives the type, joined over the module: the result
    /// of a function without a declared one (`f()`), also that it has no value, a name that a closure
    /// keeps (`record.name`), and a record or an enum that a call gives a type parameter (`f<T>`).
    pub(super) learned: BTreeMap<String, Fact>,
    /// The types (`an `Option``, `a tuple of 2`) that a place declares and that got a value of
    /// another shape there: no value that is declared so is proven to be one.
    pub(super) unfit: BTreeSet<String>,
    /// The enums with written numbers whose values a list or a map of std keeps as integers; `true`
    /// for the number of a value (see [`super::written_numbers`]).
    pub(super) kept: BTreeSet<(String, bool)>,
    /// The local bindings with an integer out of a list that get another integer too, by site.
    pub(super) mixed: BTreeSet<usize>,
    /// The operands of `==` and `!=` that are built, by address and kind: the mark of `unfit` does
    /// not reach them. Set for the statements of one walk; no other module reads it.
    pub(super) built: BTreeSet<(usize, super::parts::built::Kind)>,
}

impl Contradicted {
    /// Add every slot of `other`; whether any was new.
    pub(super) fn absorb(&mut self, other: Contradicted) -> bool {
        fn absorb_map<K: Ord, V: Ord>(
            into: &mut BTreeMap<K, BTreeSet<V>>,
            from: BTreeMap<K, BTreeSet<V>>,
        ) -> bool {
            let mut grew = false;
            for (key, values) in from {
                let at = into.entry(key).or_default();
                for value in values {
                    grew |= at.insert(value);
                }
            }
            grew
        }
        fn absorb_set<V: Ord>(into: &mut BTreeSet<V>, from: BTreeSet<V>) -> bool {
            from.into_iter()
                .fold(false, |grew, v| into.insert(v) | grew)
        }
        let mut grew = absorb_map(&mut self.params, other.params);
        grew |= absorb_map(&mut self.fields, other.fields);
        grew |= absorb_map(&mut self.payloads, other.payloads);
        grew |= absorb_set(&mut self.returns, other.returns);
        grew |= absorb_set(&mut self.globals, other.globals);
        grew |= absorb_set(&mut self.unfit, other.unfit);
        grew |= absorb_set(&mut self.kept, other.kept);
        grew |= absorb_set(&mut self.mixed, other.mixed);
        grew |= absorb_set(&mut self.moved, other.moved);
        grew |= absorb_set(&mut self.typed_starts, other.typed_starts);
        grew |= absorb_set(&mut self.number_ways, other.number_ways);
        grew |= absorb_set(&mut self.zero_starts, other.zero_starts);
        grew |= absorb_set(&mut self.float_stores, other.float_stores);
        grew |= absorb_set(&mut self.derived_starts, other.derived_starts);
        grew |= absorb_set(&mut self.escaped_records, other.escaped_records);
        for element in other.elements {
            grew |= self.add_element(element);
        }
        for (site, fact) in other.locals {
            grew |= self.add_local(site, fact);
        }
        for (key, fact) in other.learned {
            grew |= self.learn(key, fact);
        }
        grew |= other.escaped_raw && !std::mem::replace(&mut self.escaped_raw, true);
        grew
    }

    /// The slots other modules of a project build can declare or read:
    /// every one but the module's own local and module-level bindings and
    /// its element facts. Element facts are keyed by fact, not by slot, so
    /// one module's store into its own `[u8; N]` names every `[u8; N]` of
    /// the project: the project summary keeps them per module instead and
    /// gives them only to the modules that can exchange a collection with it
    /// (see `project::Summary::seed`).
    #[cfg(feature = "cross-module-imports")]
    pub(super) fn shared(&self, pin: impl Fn(Fact) -> Option<Fact>) -> Contradicted {
        let learned = self.learned.iter();
        Contradicted {
            learned: learned
                .map(|(key, fact)| (key.clone(), pin(fact.clone()).unwrap_or(Fact::Unknown)))
                .collect(),
            locals: BTreeMap::new(),
            mixed: BTreeSet::new(),
            moved: BTreeSet::new(),
            typed_starts: BTreeSet::new(),
            number_ways: BTreeSet::new(),
            zero_starts: BTreeSet::new(),
            float_stores: BTreeSet::new(),
            derived_starts: BTreeSet::new(),
            globals: BTreeSet::new(),
            elements: Vec::new(),
            ..self.clone()
        }
    }

    /// Record a value with `fact` assigned to the local binding at `site`;
    /// whether the recorded fact changed.
    pub(super) fn add_local(&mut self, site: usize, fact: Fact) -> bool {
        match self.locals.get_mut(&site) {
            Some(at) => {
                let joined = super::facts::join(at.clone(), fact);
                let grew = !joined.is_exactly(at);
                *at = joined;
                grew
            }
            None => {
                self.locals.insert(site, fact);
                true
            }
        }
    }

    /// Forget each store into a declared slot, so each one holds what is declared; whether there
    /// was one.
    pub(super) fn forget_stores(&mut self) -> bool {
        let mut any = !std::mem::take(&mut self.params).is_empty();
        any |= !std::mem::take(&mut self.fields).is_empty();
        any |= !std::mem::take(&mut self.payloads).is_empty();
        for names in [&mut self.returns, &mut self.globals] {
            any |= !std::mem::take(names).is_empty();
        }
        any | !std::mem::take(&mut self.elements).is_empty()
    }

    /// Join `fact` to what is known under `key`; whether that changed.
    pub(super) fn learn(&mut self, key: String, fact: Fact) -> bool {
        let before = self.learned.get(&key).cloned();
        let after = super::facts::join(before.clone().unwrap_or(Fact::Never), fact);
        let grew = !before.is_some_and(|before| before.is_exactly(&after));
        self.learned.insert(key, after);
        grew
    }

    /// A string was handed to a callee that can keep it in one of `records`; with no record
    /// type, in raw memory.
    pub(super) fn escaped(&mut self, records: BTreeSet<String>) {
        if records.is_empty() {
            self.escaped_raw = true;
        }
        self.escaped_records.extend(records);
    }

    /// Record an element fact; whether it was new.
    pub(super) fn add_element(&mut self, element: Fact) -> bool {
        let new = !self.elements.contains(&element);
        if new {
            self.elements.push(element);
        }
        new
    }

    /// The fact of one element of a collection whose elements have `element`.
    pub(super) fn element(&self, element: Fact) -> Fact {
        let stored = self.elements.contains(&element) || self.elements.contains(&Fact::Unknown);
        if stored && !matches!(element, Fact::Unknown | Fact::Never | Fact::Any) {
            element.maybe()
        } else {
            element
        }
    }
}

/// Whether a value with `fact` may be, or have a part that may be, a string
/// on some path: a string, a maybe-string, a value of a type this module
/// cannot see ([`Fact::Any`]), or a value whose type the pass did not
/// establish ([`Fact::Unknown`]). A value is taken to hold no string only
/// when its type is known to hold none.
pub(super) fn holds_str(fact: &Fact) -> bool {
    holds(fact, &|fact| {
        matches!(
            fact,
            Fact::Str(_) | Fact::MaybeStr | Fact::Any | Fact::Unknown
        )
    })
}

/// As [`holds_str`], and some store or declaration says so: a value of a type that the pass did
/// not establish is no reason.
pub(super) fn may_be_str(fact: &Fact) -> bool {
    holds(fact, &|fact| {
        matches!(fact, Fact::Str(_) | Fact::MaybeStr | Fact::Any)
    })
}

/// Whether `fact` or a part of it is `wanted`.
pub(super) fn holds(fact: &Fact, wanted: &dyn Fn(&Fact) -> bool) -> bool {
    match fact {
        fact if wanted(fact) => true,
        Fact::Elems(part, _) | Fact::Map(part, _) => holds(part, wanted),
        Fact::Sum(ok, err, _) => holds(ok, wanted) || holds(err, wanted),
        Fact::Tuple(parts, _) => parts.iter().any(|part| holds(part, wanted)),
        _ => false,
    }
}

/// Whether storing a value with fact `value` where `declared` is declared
/// stores what the declaration says the slot cannot hold, at any depth: a
/// value that may be a string ([`holds_str`], so also a value whose type the
/// pass did not establish) where no string is declared, or a value not
/// proven a string where a string is declared. A slot whose type is not
/// known or not visible proves nothing, so no store contradicts it.
pub(super) fn contradicts(declared: &Fact, value: &Fact) -> bool {
    let part = |d: &Fact, v: &Fact| !is_unit(d) && contradicts(d, v);
    match (declared, value) {
        (Fact::Unknown | Fact::MaybeStr | Fact::Any, _) | (_, Fact::Never) => false,
        // A declared unit that is no written one; as a part it says nothing about the others.
        (Fact::Tuple(parts, _), Fact::NotStr(kind)) if parts.is_empty() => {
            matches!(kind.0.0, Num::NoValue(_))
        }
        (_, value) if value.is_elsewhere() => false,
        // A record is no string, whatever is stored there.
        (Fact::Record(_) | Fact::Boxed(_) | Fact::Enum(..), _) => false,
        (Fact::Vec(_) | Fact::Pointer(_) | Fact::Enums | Fact::Mixed(_), _) => false,
        (Fact::Str(_), value) => *value != Fact::STR,
        (Fact::Elems(d, _), Fact::Elems(v, _)) | (Fact::Map(d, _), Fact::Map(v, _)) => {
            contradicts(d, v)
        }
        (Fact::Tuple(ds, _), Fact::Tuple(vs, _)) => ds.iter().zip(vs).any(|(d, v)| part(d, v)),
        (Fact::Sum(d, e, _), Fact::Sum(v, f, _)) => part(d, v) || part(e, f),
        (_, value) => holds_str(value),
    }
}

/// Whether `value` is a list or a map literal without entries where `declared` is a list or a map.
/// It stores nothing there, as `array<T>.new()` does not, so the declaration still proves the
/// type of each entry. `{}` is an empty set or list too. An element of a tensor and of `bytes` has
/// no type ([`Fact::Never`]) that a later store could take away, so those are left out.
pub(super) fn stores_nothing(declared: &Fact, value: &Node) -> bool {
    match (declared, value) {
        (_, Node::Paren(inner, _)) => stores_nothing(declared, inner),
        (Fact::Elems(of, _), _) if **of == Fact::Never => false,
        (Fact::Elems(_, _), Node::ArrayLit { elements, .. }) => elements.is_empty(),
        (Fact::Elems(_, _) | Fact::Map(..), Node::MapLit { entries, .. }) => entries.is_empty(),
        _ => false,
    }
}

/// Whether a value with `fact` is the address of a record, whose numbers are its parts.
pub(super) fn is_record(fact: &Fact) -> bool {
    matches!(
        fact,
        Fact::Record(_)
            | Fact::Boxed(_)
            | Fact::Vec(_)
            | Fact::Tuple(..)
            | Fact::Sum(..)
            | Fact::Map(..)
            | Fact::Enums
            | Fact::Mixed(_)
    ) || matches!(fact, Fact::Elems(element, _) if **element != Fact::Never)
}

/// The key of struct `owner` in [`Contradicted::fields`]: its bare name, so a
/// struct named through its module (`provider.Box`, `crate.provider.Box`)
/// and by its own module (`Box`) share one entry.
pub(super) fn struct_key(owner: &str) -> &str {
    owner.rsplit('.').next().unwrap_or(owner)
}

/// Whether `node` is the integer literal `0`: the null handle, the one
/// integer a `string` slot may hold.
pub(super) fn is_null(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(0), _) => true,
        Node::Paren(inner, _) => is_null(inner),
        _ => false,
    }
}

/// Is `callee` a local value that a call of this name would call? A closure is
/// not one: its call is rewritten before this pass, so a call that still has the
/// name of a closure is written with its module (`limits.g(1)`).
pub(super) fn holds_local(env: &Env, callee: &str) -> bool {
    env.get(callee).is_some_and(
        |bound| !matches!(&bound.fact, Fact::Record(name) if name.starts_with(CLOSURE_RECORD)),
    )
}

/// The names that `stmts` assign, but not those that a function or a closure in them assigns.
pub(super) fn assigned_in(stmts: &[Node]) -> BTreeSet<String> {
    let mut assigned = BTreeSet::new();
    let mut pending: Vec<&Node> = stmts.iter().rev().collect();
    while let Some(node) = pending.pop() {
        match node {
            Node::Assign { name, value, .. } => {
                assigned.insert(name.clone());
                pending.push(value);
            }
            // Each declaration owns its own assignment analysis.
            Node::FnDef(..) | Node::Closure(..) => {}
            _ => {
                let children = crate::eval::closures::node_children_ref(node);
                pending.extend(children.into_iter().rev());
            }
        }
    }
    assigned
}
