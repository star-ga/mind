// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The values that the walk found at a place of another type, by their span. The walk says after
//! each statement which function holds the ones found last, so it asks for these alone: a look at
//! all of them after each statement would take the square of a program with many warnings.

use std::collections::BTreeMap;
use std::ops::Deref;

use super::Refused;

/// The start and the end of a value in the source.
type Place = (usize, usize);

#[derive(Default)]
pub(super) struct Misplaced {
    all: BTreeMap<Place, Refused>,
    /// The places found since the last function was named, some of them more than once.
    last: Vec<Place>,
}

impl Deref for Misplaced {
    type Target = BTreeMap<Place, Refused>;

    fn deref(&self) -> &Self::Target {
        &self.all
    }
}

impl Misplaced {
    /// Record `found` in the place of what was found there.
    pub(super) fn insert(&mut self, at: Place, found: Refused) {
        self.last.push(at);
        self.all.insert(at, found);
    }

    /// Record `found` when nothing was found there.
    pub(super) fn insert_new(&mut self, at: Place, found: Refused) {
        if !self.all.contains_key(&at) {
            self.insert(at, found);
        }
    }

    pub(super) fn get_mut(&mut self, at: &Place) -> Option<&mut Refused> {
        self.all.get_mut(at)
    }

    pub(super) fn iter_mut(&mut self) -> impl Iterator<Item = (&Place, &mut Refused)> {
        self.all.iter_mut()
    }

    pub(super) fn into_values(self) -> impl Iterator<Item = Refused> {
        self.all.into_values()
    }

    /// The function `owner` holds the values that were found last. One of the module itself goes
    /// to the next function.
    pub(super) fn own(&mut self, owner: Option<&str>) {
        let Some(owner) = owner else {
            return;
        };
        for at in self.last.drain(..) {
            let found = self.all.get_mut(&at);
            if let Some(found) = found.filter(|found| found.function.is_none()) {
                found.function = Some(owner.to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::RefusedKind;
    use super::super::borders::refused;
    use super::*;
    use crate::ast::Span;

    fn found() -> Refused {
        refused(RefusedKind::Type, Span::new(1, 2), String::new())
    }

    #[test]
    fn a_finding_belongs_to_the_function_that_is_named_next() {
        let mut all = Misplaced::default();
        all.insert((1, 2), found());
        all.own(None);
        all.insert((3, 4), found());
        all.own(Some("first"));
        assert!(all.last.is_empty(), "each finding is asked for once");
        // A refusal takes the place of the finding at 1, and the one at 3 stays.
        all.insert((1, 2), found());
        all.insert_new((3, 4), found());
        all.insert_new((5, 6), found());
        all.own(Some("second"));
        let functions: Vec<_> = all.values().map(|one| one.function.as_deref()).collect();
        assert_eq!(functions, [Some("second"), Some("first"), Some("second")]);
    }
}
