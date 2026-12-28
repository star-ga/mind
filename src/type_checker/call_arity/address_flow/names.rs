// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names in scope of the walk, and what each way of a branch or a loop changes in them.
//!
//! A way starts with the names around it, and only the names that it changes are put together
//! with those of the other ways. So a way notes what a changed name held before, and its end
//! gives that back: no way copies all names.

use std::collections::{BTreeMap, HashMap};

use super::facts::Slot;

#[derive(Default)]
pub(super) struct Names<'a> {
    /// The innermost last.
    slots: Vec<Slot<'a>>,
    /// The places of each name in `slots`, the innermost last.
    places: HashMap<&'a str, Vec<usize>>,
    /// What a slot held before a change inside of an open way, the last change last.
    before: Vec<(usize, Slot<'a>)>,
    ways: usize,
}

/// Where a way starts.
pub(super) struct Start {
    len: usize,
    before: usize,
}

/// What a way leaves in the slots that it changed.
pub(super) type Changes<'a> = BTreeMap<usize, Slot<'a>>;

impl<'a> Names<'a> {
    pub(super) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(super) fn push(&mut self, slot: Slot<'a>) {
        self.places
            .entry(slot.name)
            .or_default()
            .push(self.slots.len());
        self.slots.push(slot);
    }

    pub(super) fn truncate(&mut self, len: usize) {
        for slot in self.slots.drain(len..) {
            if let Some(places) = self.places.get_mut(slot.name) {
                places.pop();
            }
        }
    }

    /// Is `name` bound behind the first `len` slots?
    pub(super) fn is_bound_after(&self, len: usize, name: &str) -> bool {
        self.place(name).is_some_and(|at| at >= len)
    }

    fn place(&self, name: &str) -> Option<usize> {
        self.places.get(name)?.last().copied()
    }

    pub(super) fn get(&self, name: &str) -> Option<&Slot<'a>> {
        self.slots.get(self.place(name)?)
    }

    /// The slot of `name`, to change it.
    pub(super) fn change(&mut self, name: &str) -> Option<&mut Slot<'a>> {
        let at = self.place(name)?;
        self.change_at(at)
    }

    pub(super) fn change_at(&mut self, at: usize) -> Option<&mut Slot<'a>> {
        let slot = self.slots.get_mut(at)?;
        if self.ways > 0 {
            self.before.push((at, slot.clone()));
        }
        Some(slot)
    }

    pub(super) fn start_way(&mut self) -> Start {
        self.ways += 1;
        Start {
            len: self.slots.len(),
            before: self.before.len(),
        }
    }

    /// The names are again what they were at `start`.
    pub(super) fn end_way(&mut self, start: &Start) -> Changes<'a> {
        self.ways -= 1;
        self.truncate(start.len);
        let mut changes = Changes::new();
        for (at, old) in self.before.drain(start.before..).rev() {
            if let Some(slot) = self.slots.get_mut(at) {
                let now = std::mem::replace(slot, old);
                changes.entry(at).or_insert(now);
            }
        }
        changes
    }

    /// What `way` leaves in the slot at `at`.
    pub(super) fn after<'s>(&'s self, way: &'s Changes<'a>, at: usize) -> Option<&'s Slot<'a>> {
        way.get(&at).or_else(|| self.slots.get(at))
    }
}
