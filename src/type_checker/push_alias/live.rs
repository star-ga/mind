// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The pushes that are open at one place of the walk, by the path that each changed, and a
//! record of each change: a way through a branch is undone without a copy of all of them.

use std::collections::BTreeMap;
use std::collections::btree_map::Entry;

use super::parts::Open;

/// The place of a push in the source.
type At = (usize, usize);

/// The pushes on one path: the place and the words of each.
type Pushes = BTreeMap<At, String>;

enum Change {
    Added(String, At),
    Removed(String, Pushes),
}

#[derive(Default)]
pub(super) struct Live {
    paths: BTreeMap<String, Pushes>,
    changes: Vec<Change>,
}

impl Live {
    pub(super) fn add(&mut self, push: Open) {
        let pushes = self.paths.entry(push.path.clone()).or_default();
        if let Entry::Vacant(place) = pushes.entry(push.at) {
            place.insert(push.message);
            self.changes.push(Change::Added(push.path, push.at));
        }
    }

    /// `name` has a new value: nothing of the old one can be read by it.
    pub(super) fn kill(&mut self, name: &str) {
        for path in self.within(name) {
            if let Some(pushes) = self.paths.remove(&path) {
                self.changes.push(Change::Removed(path, pushes));
            }
        }
    }

    /// `read` is read: each push on it, on a part of it or on a value around it is found. One
    /// that is found goes, for good: it has its warning.
    pub(super) fn read(&mut self, read: &str, found: &mut BTreeMap<At, String>) {
        if self.paths.is_empty() {
            return;
        }
        let around = read
            .match_indices('.')
            .map(|(at, _)| read[..at].to_string());
        let paths: Vec<_> = around.chain(self.within(read)).collect();
        for path in paths {
            found.extend(self.paths.remove(&path).into_iter().flatten());
        }
    }

    /// The paths with a push that are `name` or under it.
    fn within(&self, name: &str) -> Vec<String> {
        let under = format!("{name}.");
        let parts = self.paths.range(under.clone()..);
        let parts = parts.take_while(|(path, _)| path.starts_with(&under));
        let own = self.paths.contains_key(name).then(|| name.to_string());
        own.into_iter()
            .chain(parts.map(|(path, _)| path.clone()))
            .collect()
    }

    pub(super) fn mark(&self) -> usize {
        self.changes.len()
    }

    /// The pushes that were added after `mark` and are still open.
    pub(super) fn since(&self, mark: usize) -> Vec<Open> {
        let added = self.changes[mark..].iter().filter_map(|change| {
            let Change::Added(path, at) = change else {
                return None;
            };
            let message = self.paths.get(path)?.get(at)?.clone();
            Some(Open {
                path: path.clone(),
                at: *at,
                message,
            })
        });
        added.collect()
    }

    /// Put back what was open at `mark`, but for what was found since.
    pub(super) fn undo(&mut self, mark: usize) {
        while self.changes.len() > mark {
            match self.changes.pop() {
                Some(Change::Added(path, at)) => {
                    if let Some(pushes) = self.paths.get_mut(&path) {
                        pushes.remove(&at);
                        if pushes.is_empty() {
                            self.paths.remove(&path);
                        }
                    }
                }
                Some(Change::Removed(path, pushes)) => {
                    self.paths.insert(path, pushes);
                }
                None => {}
            }
        }
    }
}
