// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one SSA scope both verifiers thread through nested regions. A region
//! takes a `mark` and `rollback` undoes the ids defined after it, so R regions
//! over D live ids cost O((D + R) log D), not one O(D) copy per region.

use std::collections::{BTreeMap, BTreeSet};

use super::ids::ValueIdSet;
use crate::ir::ValueId;

/// Receives the ids a control-flow node exposes (`expose_region_definitions`).
pub(crate) trait DefSink {
    fn add(&mut self, id: ValueId);
}

impl DefSink for BTreeSet<ValueId> {
    fn add(&mut self, id: ValueId) {
        self.insert(id);
    }
}

/// A scope with an undo log, optionally layered over `verify_module`'s
/// top-level set (read, never copied).
pub(super) struct Scope<'a> {
    base: Option<&'a ValueIdSet>,
    /// Each id defined here, with its position in `log`.
    defs: BTreeMap<ValueId, usize>,
    log: Vec<ValueId>,
}

impl<'a> Scope<'a> {
    pub(super) fn new() -> Self {
        let (base, defs, log) = (None, BTreeMap::new(), Vec::new());
        Self { base, defs, log }
    }

    #[cfg(feature = "std-surface")]
    pub(super) fn over(base: &'a ValueIdSet) -> Self {
        let base = Some(base);
        Self {
            base,
            ..Self::new()
        }
    }

    pub(super) fn contains(&self, id: &ValueId) -> bool {
        self.base.is_some_and(|b| b.contains(*id)) || self.defs.contains_key(id)
    }

    /// Adds `id`; returns whether it was absent (the `BTreeSet::insert` contract).
    pub(super) fn insert(&mut self, id: ValueId) -> bool {
        let absent = !self.contains(&id);
        if absent {
            self.defs.insert(id, self.log.len());
            self.log.push(id);
        }
        absent
    }

    #[cfg(feature = "std-surface")]
    pub(super) fn mark(&self) -> usize {
        self.log.len()
    }

    /// Was `id` defined before `mark`?
    #[cfg(feature = "std-surface")]
    pub(super) fn contains_before(&self, mark: usize, id: &ValueId) -> bool {
        self.base.is_some_and(|b| b.contains(*id)) || self.defs.get(id).is_some_and(|&p| p < mark)
    }

    /// Undo every definition after `mark`; returns those ids, sorted.
    #[cfg(feature = "std-surface")]
    pub(super) fn rollback(&mut self, mark: usize) -> Vec<ValueId> {
        let mut undone = self.log.split_off(mark.min(self.log.len()));
        undone.iter().for_each(|id| _ = self.defs.remove(id));
        undone.sort_unstable();
        undone
    }
}

impl DefSink for Scope<'_> {
    fn add(&mut self, id: ValueId) {
        self.insert(id);
    }
}

#[cfg(all(test, feature = "std-surface"))]
mod tests {
    use super::*;

    #[test]
    fn rollback_undoes_exactly_the_ids_after_the_mark() {
        let mut base = ValueIdSet::with_bound(8);
        base.insert(ValueId(1));
        let mut scope = Scope::over(&base);
        assert!(!scope.insert(ValueId(1)), "a base id is already defined");
        assert!(scope.insert(ValueId(2)));
        let mark = scope.mark();
        assert!(scope.insert(ValueId(9)));
        assert!(scope.insert(ValueId(4)));
        assert!(scope.contains_before(mark, &ValueId(2)));
        assert!(scope.contains_before(mark, &ValueId(1)));
        assert!(!scope.contains_before(mark, &ValueId(9)));
        assert_eq!(scope.rollback(mark), vec![ValueId(4), ValueId(9)]);
        assert!(!scope.contains(&ValueId(9)) && !scope.contains(&ValueId(4)));
        assert!(scope.contains(&ValueId(2)) && scope.contains(&ValueId(1)));
        assert!(
            scope.insert(ValueId(9)),
            "an undone id may be defined again"
        );
    }
}
