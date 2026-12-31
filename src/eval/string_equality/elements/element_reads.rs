// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two records of another layout, where the line that reads the field cannot be followed. A record
//! at the place of another one gets a warning, and the lowering of the program knows only the
//! elements that release 0.10.8 knew (`release_0108`). The warning is a refusal where release 0.10.8
//! gave both records one layout. A name without a written type is a place of the type of its first
//! value.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::struct_resolver::release_0108;

use super::super::borders::refused;
use super::super::facts::{Decls, Env, Fact};
use super::super::refused::{Refused, RefusedKind};
use super::bare;
use super::declared::Read;
use super::open_lists::is_untyped;
use super::same_layout::{Cast, MANY, OTHER, holds_record};
use super::type_names::Judge;

mod lines;
mod names;
use lines::Lines;

/// Tell the lowering whether the program puts a record at the place of one of another layout.
pub(in super::super) fn tell_lowering() {
    #[cfg(feature = "cross-module-imports")]
    let apart = super::super::project::current().is_some_and(|all| is_apart(all.apart));
    #[cfg(not(feature = "cross-module-imports"))]
    let apart = false;
    release_0108::note(apart);
}

/// The bits of [`Decls::apart_bits`].
const APART: u8 = 4;
const UNTYPED: u8 = 2;
const FILLED: u8 = 1;

/// Do the `bits` of the modules of a program say that a record may stand at the place of another one?
fn is_apart(bits: u8) -> bool {
    bits & APART != 0 || bits & (UNTYPED | FILLED) == UNTYPED | FILLED
}

/// The start and the end of a value in the source.
type At = (usize, usize);

/// What one walk finds of such records.
#[derive(Clone, Debug, Default)]
pub(in super::super) struct Records {
    /// What a name without a written type holds first, by its site: a record or one in parts.
    first: RefCell<BTreeMap<usize, Fact>>,
    /// The place of a warned value, the record of the place and the record of the value.
    apart: RefCell<Vec<(At, String, String)>>,
    /// What to say of each cast between such records, by its place: it gives no warning.
    casts: RefCell<BTreeMap<At, (Span, String)>>,
    /// Does a cast make a record of a number? Nobody can tell which record stands there.
    handles: Cell<bool>,
    /// Does a list of records stand at a place whose type says no element?
    untyped: Cell<bool>,
    /// Does a store put a record in a list whose type says no element, and that is no new one?
    filled: Cell<bool>,
    /// The records of other modules that this one names without the module.
    bare: RefCell<BTreeSet<String>>,
}

impl Decls {
    /// Note the first value of the name at `site`, whose type nobody writes.
    pub(in super::super) fn note_first(&self, site: usize, fact: &Fact) {
        if holds_record(fact) {
            self.records.first.borrow_mut().insert(site, fact.clone());
        }
    }

    /// Judge `value` with the fact `found`, given to the name at `site`, whose type nobody writes.
    pub(in super::super) fn judge_second(
        &self,
        site: usize,
        (value, found): (&Node, &Fact),
        env: &Env,
    ) {
        let first = self.records.first.borrow().get(&site).cloned();
        match first {
            Some(first @ Fact::Record(_)) => {
                if matches!(found, Fact::Record(_)) || found.is_some_record() {
                    self.refuses_other_type(&first, (value, found), env, Judge::Kinds);
                }
            }
            Some(first) => drop(self.refuses_other_record(&first, value, env)),
            None => {}
        }
    }

    /// Judge `value`, stored into the collection `receiver` with elements `element`, whose type
    /// nobody writes: the first value of a name gives the type of each read.
    pub(in super::super) fn refuses_untyped_store(
        &self,
        receiver: &Node,
        element: Option<&Fact>,
        value: &Node,
        env: &Env,
    ) -> bool {
        let first = || {
            let Node::Lit(Literal::Ident(name), _) = receiver else {
                return None;
            };
            let (site, _) = env.get(name)?.site?;
            match self.records.first.borrow().get(&site)? {
                Fact::Elems(of, _) | Fact::Vec(of) | Fact::Map(of, _) => Some((**of).clone()),
                _ => None,
            }
        };
        let want = first().or_else(|| element.cloned());
        want.is_some_and(|want| self.refuses_other_record(&want, value, env))
    }

    pub(super) fn report_type(&self, read: Read, at: Span, (want, found): (&Fact, &Fact)) {
        let kind = match read {
            Read::Wrong => RefusedKind::Type,
            _ => {
                self.note_apart((at.start(), at.end()), want, found);
                RefusedKind::TypeLater
            }
        };
        self.report(refused(kind, at, self.other_text(want, found)));
    }

    /// The refusal of a cast from `from` to `to`: E2001 where a field has another place, a warning
    /// where one has a value of another kind. `settle_one_layout` judges a field that is missing.
    pub(in super::super) fn cast_record(
        &self,
        to: &Fact,
        from: &Fact,
        at: Span,
    ) -> Option<Refused> {
        if from.is_number() && holds_record(to) {
            self.records.handles.set(true);
        }
        self.other_field_in(to, from)?;
        let (place, text) = ((at.start(), at.end()), self.other_text(to, from));
        if self.has_cast(Cast::Moves, to, from) {
            let kind = match self.reads_by_name() {
                true => RefusedKind::TypeLater,
                false => RefusedKind::Type,
            };
            return Some(refused(kind, at, text));
        }
        self.note_apart(place, to, from);
        if self.has_cast(Cast::Reads, to, from) {
            return Some(refused(RefusedKind::TypeLater, at, text));
        }
        self.records.casts.borrow_mut().insert(place, (at, text));
        None
    }

    /// Note each record in `found` that stands where `want` has one of another layout.
    fn note_apart(&self, at: At, want: &Fact, found: &Fact) {
        let part = |a: &Fact, b: &Fact| self.note_apart(at, a, b);
        let each = |ways: &BTreeSet<String>, note: &dyn Fn(&Fact)| {
            let known = ways
                .iter()
                .filter(|way| ![OTHER, MANY].contains(&way.as_str()));
            known.for_each(|way| note(&Fact::Record(way.clone())));
        };
        match (want, found) {
            (Fact::Record(a), Fact::Record(b)) => {
                if !self.one_record(a, b) && self.other_field(a, b).is_some() {
                    let pair = (at, a.clone(), b.clone());
                    self.records.apart.borrow_mut().push(pair);
                }
            }
            (Fact::Record(_), Fact::Mixed(ways)) => each(ways, &|way| part(want, way)),
            (Fact::Mixed(ways), _) => each(ways, &|way| part(way, found)),
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => {
                part(a, b);
                part(&k.0, &l.0);
            }
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => {
                part(a, b);
                part(e, f);
            }
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                a.iter().zip(b).for_each(|(a, b)| part(a, b));
            }
            (_, number) if number.is_number() && holds_record(want) => {
                self.records.handles.set(true);
            }
            _ => {}
        }
    }

    /// Note that the module writes `ty` for the record `name`.
    pub(in super::super) fn note_bare_name(&self, ty: &TypeAnn, name: &str) {
        if name != bare(name) && matches!(ty, TypeAnn::Named(written) if written == bare(name)) {
            self.records.bare.borrow_mut().insert(name.to_string());
        }
    }

    /// The record of a literal `name { .. }`.
    pub(in super::super) fn literal_fact(&self, name: &str) -> Fact {
        let fact = self.struct_fact(name);
        if let Fact::Record(full) = &fact {
            self.note_bare_name(&TypeAnn::Named(name.to_string()), full);
        }
        fact
    }

    /// Does the module name `a` or `b` without the module, and is it the name of both? Release 0.10.8
    /// refused the name of two imported modules, or took the other one of the two.
    fn is_name_of_two(&self, a: &str, b: &str) -> bool {
        let written = self.records.bare.borrow();
        let own = [a, b].iter().any(|name| *name == bare(name));
        !own && bare(a) == bare(b) && (written.contains(a) || written.contains(b))
    }

    /// Did a third module name the own record of this one? Release 0.10.8 gave its layout to each
    /// module that writes the bare name and does not declare it, so the values were right.
    fn was_one_layout(&self, want: &str, found: &str, modules: &[&Lines]) -> bool {
        let is_own = |name: &str| !name.contains('.');
        let (own, far) = match (is_own(want), is_own(found)) {
            (true, false) => (want, found),
            (false, true) => (found, want),
            _ => return false,
        };
        let is_named = bare(far) == own || modules.iter().any(|lines| lines.aliases.contains(own));
        let reads = |lines: &Lines| {
            let mut fields = lines.fields_of(want, found);
            fields.any(|at| self.is_apart(want, found, at))
        };
        let third = |lines: &&&Lines| !lines.declared.contains(own);
        is_named
            && modules
                .iter()
                .filter(third)
                .any(|&lines| match own == found {
                    true => reads(lines),
                    false => lines.literals.contains(own),
                })
    }

    /// Does the interpreter run the module? It reads a field by its name, so the value is right.
    pub(super) fn reads_by_name(&self) -> bool {
        #[cfg(feature = "cross-module-imports")]
        if crate::test::by_name::is_set() {
            return true;
        }
        !self.supplied.is_empty()
    }

    /// Is `kind` a warning of a value that a line of the module may read wrong?
    pub(super) fn may_lose(&self, kind: RefusedKind) -> bool {
        match kind {
            RefusedKind::TypeLater => !self.reads_by_name(),
            _ => kind == RefusedKind::ReadAs(false),
        }
    }

    /// Forget what the last walk found.
    pub(in super::super) fn forget_records(&self) {
        self.records.first.take();
        self.records.apart.take();
        self.records.casts.take();
        self.records.handles.take();
        self.records.untyped.take();
        self.records.filled.take();
    }

    /// Is `value` a list at a place of `want`, one with records, and can nobody tell which records it
    /// holds? A new one holds none, and a value in ways or in parts is judged by each of them.
    pub(super) fn is_unknown(
        &self,
        want: &Fact,
        (value, found): (&Node, &Fact),
        env: &Env,
    ) -> bool {
        if !is_untyped(want, found) || self.starts_empty(value, env) {
            return false;
        }
        let in_parts = match value {
            Node::Paren(..) | Node::Block { .. } | Node::If { .. } | Node::Match { .. } => true,
            Node::Tuple { .. } | Node::ArrayLit { .. } | Node::MapLit { .. } => true,
            Node::Call { callee, .. } => {
                matches!(want, Fact::Sum(..)) && self.builtin_variant(callee).is_some()
            }
            _ => false,
        };
        if !in_parts {
            self.records.handles.set(true);
        }
        true
    }

    /// Note a list of records at a place of the type `declared`, which says no element.
    pub(super) fn note_untyped(&self, declared: &Fact, found: &Fact) {
        if is_untyped(found, declared) {
            self.records.untyped.set(true);
        }
    }

    /// Note a record in a list whose type says no element: a list of other records may be the same.
    pub(super) fn note_filled(&self) {
        self.records.filled.set(true);
    }

    /// Can the module put a record at the place of one of another layout? A sum of [`APART`],
    /// [`UNTYPED`] and [`FILLED`], for the modules of a project do it together.
    pub(in super::super) fn apart_bits(&self) -> u8 {
        let of = &self.records;
        let apart = !of.apart.borrow().is_empty() || of.handles.get();
        let bits = [
            (apart, APART),
            (of.untyped.get(), UNTYPED),
            (of.filled.get(), FILLED),
        ];
        let bits = bits.iter().filter(|(is, _)| *is && !self.reads_by_name());
        bits.map(|(_, bit)| bit).sum()
    }

    fn has_apart(&self) -> bool {
        is_apart(self.apart_bits())
    }

    /// Tell the lowering of the module that it does.
    pub(in super::super) fn tell_lowering(&self) {
        if self.has_apart() {
            release_0108::note(true);
        }
    }

    /// Refuse the warned records of `runs`, the statements of the module, that had one layout in
    /// release 0.10.8, where a line of the program reads a field that stands apart in them now.
    pub(in super::super) fn settle_one_layout(&self, runs: &[&[Node]]) {
        if !self.has_apart() {
            return;
        }
        let own: Vec<Lines> = runs.iter().map(|items| Lines::of(items)).collect();
        let project = lines::of_project();
        let modules: Vec<&Lines> = own.iter().chain(project.iter()).collect();
        let mut casts = self.records.casts.take();
        let owner = |at: &At| {
            let mut items = runs.iter().flat_map(|run| run.iter());
            items.find_map(|item| match item {
                Node::FnDef(fd, span) if span.start() <= at.0 && at.1 <= span.end() => {
                    Some(fd.name.clone())
                }
                _ => None,
            })
        };
        let mut misplaced = self.misplaced.borrow_mut();
        for (at, a, b) in &*self.records.apart.borrow() {
            let read = |lines: &Lines| lines.fields_of(a, b).any(|at| self.is_apart(a, b, at));
            let one = || self.is_name_of_two(a, b) || self.was_one_layout(a, b, &modules);
            if !(modules.iter().copied().any(read) && one()) {
                continue;
            }
            if let Some((span, text)) = casts.remove(at) {
                let mut cast = refused(RefusedKind::Type, span, text);
                cast.function = owner(at);
                misplaced.insert(*at, cast);
            } else if let Some(found) = misplaced.get_mut(at) {
                if found.kind == RefusedKind::TypeLater {
                    found.kind = RefusedKind::Type;
                }
            }
        }
    }
}
