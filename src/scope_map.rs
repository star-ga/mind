// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the names in scope are bound to, for a walk that enters scopes and branches.
//!
//! A walk gives each function, branch and arm the names around it and takes nothing back but
//! what it asks for. A copy of a hash table for each one makes the work grow with the square of
//! the program: N functions times N names of the module, or N branches times N locals. A clone
//! of this map is one step, and a change of a clone copies the path to one name. The path is
//! short for each order of the names, also for one that somebody chose: the tree is balanced by
//! its heights. A table of at most [`FEW`] names is a list with one owner count:
//! most functions have no more names, and a list costs less than a tree there.

use std::cmp::Ordering;
use std::fmt;
use std::rc::Rc;

use few::{FEW, Few, Gone, Held, head};

mod few;

type Link<V> = Option<Rc<Node<V>>>;

struct Node<V> {
    entry: Held<V>,
    height: u8,
    left: Link<V>,
    right: Link<V>,
}

impl<V> Clone for Node<V> {
    fn clone(&self) -> Self {
        Self {
            entry: self.entry.clone(),
            height: self.height,
            left: self.left.clone(),
            right: self.right.clone(),
        }
    }
}

/// A map from a name to `V`, read in the order of the names. `few` holds all of them or none, and with
/// a tree at `root` it holds none.
pub struct ScopeMap<V> {
    few: Option<Rc<Few<V>>>,
    root: Link<V>,
    len: usize,
}

impl<V> Default for ScopeMap<V> {
    fn default() -> Self {
        Self {
            few: None,
            root: None,
            len: 0,
        }
    }
}

impl<V> Clone for ScopeMap<V> {
    fn clone(&self) -> Self {
        Self {
            few: self.few.clone(),
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<V> ScopeMap<V> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn get(&self, name: &str) -> Option<&V> {
        if let Some(few) = &self.few {
            let index = few.find(name, head(name))?;
            return Some(&few.entry(index).1);
        }
        let mut at = self.root.as_deref();
        while let Some(node) = at {
            at = match name.cmp(&node.entry.entry().0) {
                Ordering::Equal => return Some(&node.entry.entry().1),
                Ordering::Less => node.left.as_deref(),
                Ordering::Greater => node.right.as_deref(),
            };
        }
        None
    }

    pub fn contains_key(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    fn bind(&mut self, name: String, value: V) -> Option<Gone<V>> {
        if self.root.is_none() {
            let few = Rc::make_mut(self.few.get_or_insert_default());
            let head = head(&name);
            if let Some(index) = few.find(&name, head) {
                return Some(few.replace(index, name, value));
            }
            if few.len() < FEW {
                few.add(name, head, value);
                self.len += 1;
                return None;
            }
            self.grow();
        }
        let old = put(&mut self.root, Held::One(Rc::new((name, value))));
        self.len += usize::from(old.is_none());
        old.map(Gone::Held)
    }

    /// From the list to the tree.
    fn grow(&mut self) {
        if let Some(few) = self.few.take() {
            for index in 0..few.len() {
                put(&mut self.root, few.held(index));
            }
        }
    }

    /// Bind `name` to `value` when it has no value yet.
    pub fn insert_new(&mut self, name: &str, value: V) {
        if !self.contains_key(name) {
            self.bind(name.to_string(), value);
        }
    }

    /// The names with their values, in the order of the names.
    pub fn iter(&self) -> Iter<'_, V> {
        let mut iter = Iter {
            few: self.few.as_deref().map(|few| (few, few.order())),
            index: 0,
            nodes: Vec::new(),
        };
        iter.descend(self.root.as_deref());
        iter
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.iter().map(|(name, _)| name)
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }

    /// Is this the same table, with no change since one was cloned of the other? `false` can
    /// also be said of two tables with equal entries.
    pub fn is_same(&self, other: &Self) -> bool {
        match (&self.few, &other.few, &self.root, &other.root) {
            (Some(own), Some(other), ..) => Rc::ptr_eq(own, other),
            (None, None, Some(own), Some(other)) => Rc::ptr_eq(own, other),
            _ => self.is_empty() && other.is_empty(),
        }
    }
}

impl<V: Clone> ScopeMap<V> {
    /// Bind `name` to `value`; the answer is what it was bound to.
    pub fn insert(&mut self, name: String, value: V) -> Option<V> {
        self.bind(name, value).map(Gone::value)
    }

    pub fn remove(&mut self, name: &str) -> Option<V> {
        if let Some(few) = &mut self.few {
            let index = few.find(name, head(name))?;
            self.len -= 1;
            return Some(Rc::make_mut(few).remove(index).value());
        }
        if !self.contains_key(name) {
            return None;
        }
        self.len -= 1;
        take(&mut self.root, name).map(|old| Gone::Held(old).value())
    }

    /// Keep the names of which `keep` says so.
    pub fn retain(&mut self, keep: impl Fn(&String, &V) -> bool) {
        let gone = self.iter().filter(|(name, value)| !keep(name, value));
        let gone: Vec<String> = gone.map(|(name, _)| name.clone()).collect();
        gone.iter().for_each(|name| drop(self.remove(name)));
    }
}

impl<V> Extend<(String, V)> for ScopeMap<V> {
    fn extend<I: IntoIterator<Item = (String, V)>>(&mut self, all: I) {
        all.into_iter()
            .for_each(|(name, v)| drop(self.bind(name, v)));
    }
}

impl<V> FromIterator<(String, V)> for ScopeMap<V> {
    fn from_iter<I: IntoIterator<Item = (String, V)>>(all: I) -> Self {
        let mut map = Self::default();
        map.extend(all);
        map
    }
}

impl<V: PartialEq> PartialEq for ScopeMap<V> {
    fn eq(&self, other: &Self) -> bool {
        self.is_same(other) || self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<V: Eq> Eq for ScopeMap<V> {}

impl<V: fmt::Debug> fmt::Debug for ScopeMap<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

/// The entries of the list, or the nodes whose left part is done, the next one last.
pub struct Iter<'a, V> {
    few: Option<(&'a Few<V>, [u8; FEW])>,
    index: usize,
    nodes: Vec<&'a Node<V>>,
}

impl<'a, V> Iter<'a, V> {
    fn descend(&mut self, mut at: Option<&'a Node<V>>) {
        while let Some(node) = at {
            self.nodes.push(node);
            at = node.left.as_deref();
        }
    }
}

impl<'a, V> Iterator for Iter<'a, V> {
    type Item = (&'a String, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if let Some((few, order)) = &self.few {
            let index = order[..few.len()].get(self.index)?;
            let (name, value) = few.entry(usize::from(*index));
            self.index += 1;
            return Some((name, value));
        }
        let node = self.nodes.pop()?;
        self.descend(node.right.as_deref());
        let (name, value) = node.entry.entry();
        Some((name, value))
    }
}

fn height<V>(link: &Link<V>) -> u8 {
    link.as_ref().map_or(0, |node| node.height)
}

impl<V> Node<V> {
    fn measure(&mut self) {
        self.height = 1 + height(&self.left).max(height(&self.right));
    }
}

/// Turn the tree at `link` so that its left part (`left`) or its right part stands on top.
fn turn<V>(link: &mut Link<V>, left: bool) {
    let Some(mut top) = link.take() else { return };
    let node = Rc::make_mut(&mut top);
    let side = if left {
        &mut node.left
    } else {
        &mut node.right
    };
    let Some(mut next) = side.take() else {
        *link = Some(top);
        return;
    };
    let above = Rc::make_mut(&mut next);
    let inner = if left {
        &mut above.right
    } else {
        &mut above.left
    };
    *side = inner.take();
    node.measure();
    *inner = Some(top);
    above.measure();
    *link = Some(next);
}

/// Put the heights of the two parts at `link` at most one apart. They are at most two apart.
fn balance<V>(link: &mut Link<V>) {
    let Some(node) = link.as_mut() else { return };
    let node = Rc::make_mut(node);
    let (left, right) = (height(&node.left), height(&node.right));
    if left.abs_diff(right) < 2 {
        node.measure();
        return;
    }
    let deep = left > right;
    let side = if deep {
        &mut node.left
    } else {
        &mut node.right
    };
    let parts = side.as_ref().map(|s| (height(&s.left), height(&s.right)));
    let inner_is_deeper = parts.is_some_and(|(l, r)| if deep { r > l } else { l > r });
    if inner_is_deeper {
        turn(side, !deep);
    }
    turn(link, deep);
}

/// Put `entry` at its place below `link`; the answer is the entry that had its name.
fn put<V>(link: &mut Link<V>, entry: Held<V>) -> Option<Held<V>> {
    let Some(node) = link.as_mut() else {
        *link = Some(Rc::new(Node {
            entry,
            height: 1,
            left: None,
            right: None,
        }));
        return None;
    };
    let node = Rc::make_mut(node);
    let old = match entry.entry().0.cmp(&node.entry.entry().0) {
        Ordering::Equal => return Some(std::mem::replace(&mut node.entry, entry)),
        Ordering::Less => put(&mut node.left, entry),
        Ordering::Greater => put(&mut node.right, entry),
    };
    if old.is_none() {
        balance(link);
    }
    old
}

/// Take the entry `name` out of the tree at `link`.
fn take<V>(link: &mut Link<V>, name: &str) -> Option<Held<V>> {
    let node = Rc::make_mut(link.as_mut()?);
    let old = match name.cmp(&node.entry.entry().0) {
        Ordering::Less => take(&mut node.left, name),
        Ordering::Greater => take(&mut node.right, name),
        Ordering::Equal if node.left.is_some() && node.right.is_some() => {
            let next = first(&mut node.right)?;
            Some(std::mem::replace(&mut node.entry, next))
        }
        Ordering::Equal => {
            let rest = node.left.take().or(node.right.take());
            return std::mem::replace(link, rest).map(|node| node.entry.clone());
        }
    };
    balance(link);
    old
}

/// Take the entry with the first name out of the tree at `link`.
fn first<V>(link: &mut Link<V>) -> Option<Held<V>> {
    let node = Rc::make_mut(link.as_mut()?);
    if node.left.is_some() {
        let found = first(&mut node.left);
        balance(link);
        return found;
    }
    let (entry, rest) = (node.entry.clone(), node.right.take());
    *link = rest;
    Some(entry)
}

#[cfg(test)]
mod tests;
