// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that a file sees, made once for the many passes that ask in one check of it.
//!
//! What a file sees depends on the module table, the reading module, the contested names of the
//! open unit, the captured imports, and the imports, the C names and the written calls of the
//! file. The first three are in the key. Whoever changes one of the others holds a [`Scope`]:
//! outside of every scope each question is asked anew. A debug build asks anew each time and
//! compares.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::ast::Module;
use crate::project::active_module_table::{self, FileScopeGuard, visible_fns};
use crate::project::link_names::Unit;
use crate::project::module_table::ExportedFn;

/// A function with the module that declares it.
pub(crate) type Owned = (String, ExportedFn);

/// Functions in the order of their names, one for a name.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Seen(Vec<Owned>);

impl Seen {
    fn of(owner: Option<&str>) -> Self {
        let mut all = ask(owner);
        all.sort_by(|(_, a), (_, b)| a.name.cmp(&b.name));
        all.dedup_by(|(_, later), (_, first)| later.name == first.name);
        Self(all)
    }

    pub(crate) fn get(&self, name: &str) -> Option<&Owned> {
        let at = self.0.binary_search_by(|(_, f)| f.name.as_str().cmp(name));
        Some(&self.0[at.ok()?])
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, Owned> {
        self.0.iter()
    }
}

/// [`visible_fns`]: a walk of the whole table.
pub(crate) fn ask(owner: Option<&str>) -> Vec<Owned> {
    #[cfg(test)]
    tests::ASKED.with(|asked| asked.set(asked.get() + 1));
    visible_fns(owner)
}

thread_local! {
    /// The open scope, and the number of the last one; 0 is no scope.
    static OPEN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    static KEPT: RefCell<Kept> = RefCell::default();
}

/// The imports and the C names of the file `module`, with a [`Scope`] of their own.
pub(crate) fn file_scope(module: &Module) -> (Scope, FileScopeGuard) {
    (Scope::enter(), FileScopeGuard::install(module))
}

/// What an answer holds for, beside the reader.
#[derive(Default)]
struct World {
    scope: u64,
    table: u64,
    unit: Unit,
}

impl World {
    /// This moment, when an answer may be kept.
    fn now() -> Option<Self> {
        let scope = OPEN.with(Cell::get).0;
        let table = active_module_table::with(|table| table.map(|table| table.id()))?;
        let unit = Unit::open();
        (scope != 0).then_some(Self { scope, table, unit })
    }

    fn is(&self, other: &Self) -> bool {
        self.scope == other.scope && self.table == other.table && self.unit.is(&other.unit)
    }
}

#[derive(Default)]
struct Kept {
    /// The last two answers: a file, and a module that one of its passes looks into.
    of_file: Vec<(World, Option<String>, Rc<Seen>)>,
    world: World,
    /// The functions that each module of `world` gives.
    given: BTreeMap<String, Rc<Vec<Owned>>>,
}

/// While it lives, no input of [`fns`] beside the key changes but under another scope.
pub(crate) struct Scope(u64);

impl Scope {
    pub(crate) fn enter() -> Self {
        OPEN.with(|open| {
            let (outer, last) = open.get();
            open.set((last + 1, last + 1));
            Self(outer)
        })
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        OPEN.with(|open| open.set((self.0, open.get().1)));
    }
}

/// [`visible_fns`] for the current module.
pub(crate) fn fns() -> Rc<Seen> {
    let owner = crate::qualified_enums::current_module_path();
    let Some(world) = World::now() else {
        return Rc::new(Seen::of(owner.as_deref()));
    };
    let known = KEPT.with(|kept| {
        let kept = kept.borrow();
        let mut all = kept.of_file.iter();
        let found = all.find(|(of, reader, _)| of.is(&world) && *reader == owner);
        found.map(|(.., seen)| seen.clone())
    });
    if let Some(known) = known {
        #[cfg(debug_assertions)]
        tests_apart(|| assert!(*known == Seen::of(owner.as_deref()), "stale functions"));
        return known;
    }
    let seen = Rc::new(Seen::of(owner.as_deref()));
    KEPT.with(|kept| {
        let all = &mut kept.borrow_mut().of_file;
        all.truncate(1);
        all.insert(0, (world, owner, seen.clone()));
    });
    seen
}

/// The functions of the module `lib` itself that [`visible_fns`] shows it.
pub(crate) fn given_by(lib: &str) -> Rc<Vec<Owned>> {
    let of = || {
        let all = ask(Some(lib)).into_iter();
        Rc::new(all.filter(|(owner, _)| owner == lib).collect::<Vec<_>>())
    };
    let Some(world) = World::now() else {
        return of();
    };
    let known = KEPT.with(|kept| {
        let kept = &mut *kept.borrow_mut();
        if !kept.world.is(&world) {
            kept.world = world;
            kept.given.clear();
        }
        kept.given.get(lib).cloned()
    });
    if let Some(known) = known {
        #[cfg(debug_assertions)]
        tests_apart(|| assert!(known == of(), "stale functions of a module"));
        return known;
    }
    let given = of();
    KEPT.with(|kept| {
        kept.borrow_mut()
            .given
            .insert(lib.to_string(), given.clone())
    });
    given
}

/// Compare a kept answer with a new one, which the count of the tests leaves out.
#[cfg(debug_assertions)]
fn tests_apart(compare: impl FnOnce()) {
    #[cfg(test)]
    let before = tests::ASKED.with(Cell::get);
    compare();
    #[cfg(test)]
    tests::ASKED.with(|asked| asked.set(before));
}

#[cfg(test)]
mod tests;
