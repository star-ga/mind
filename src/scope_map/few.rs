// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The short form of a table: at most [`FEW`] names, in the order in which they came.
//!
//! The names and values stand in blocks of [`BLOCK`] places. A place is written once while the
//! block has more than one owner, so a table and its copies fill one block together: a name
//! costs no memory request of its own, and a copy copies no name and no value.

use std::cell::OnceCell;
use std::rc::Rc;

/// The most names of the short form.
pub(super) const FEW: usize = 12;

const BLOCK: usize = 6;

type Block<V> = Rc<[OnceCell<(String, V)>]>;

fn block<V>() -> Block<V> {
    (0..BLOCK).map(|_| OnceCell::new()).collect()
}

/// An entry that has owners: of its own, or as a place of a block.
pub(super) enum Held<V> {
    One(Rc<(String, V)>),
    Of(Block<V>, u8),
}

impl<V> Clone for Held<V> {
    fn clone(&self) -> Self {
        match self {
            Self::One(entry) => Self::One(entry.clone()),
            Self::Of(block, at) => Self::Of(block.clone(), *at),
        }
    }
}

impl<V> Held<V> {
    pub(super) fn entry(&self) -> &(String, V) {
        match self {
            Self::One(entry) => entry,
            Self::Of(block, at) => written(block, *at),
        }
    }
}

fn written<V>(block: &Block<V>, at: u8) -> &(String, V) {
    let entry = block[usize::from(at)].get();
    entry.expect("a table names a place after it is written")
}

/// What a name was bound to, when it is bound to it no more.
pub(super) enum Gone<V> {
    Own(V),
    Held(Held<V>),
}

impl<V: Clone> Gone<V> {
    pub(super) fn value(self) -> V {
        match self {
            Self::Own(value) => value,
            Self::Held(Held::One(entry)) => Rc::unwrap_or_clone(entry).1,
            Self::Held(held) => held.entry().1.clone(),
        }
    }
}

/// `heads` and `at` have one element for each name. A place is the number of its block and the
/// number in it; the block that is filled now has the number after all of `older`, and no place
/// before `next` is free in it.
pub(super) struct Few<V> {
    heads: [u64; FEW],
    at: [(u8, u8); FEW],
    len: u8,
    next: u8,
    block: Block<V>,
    older: Vec<Block<V>>,
}

impl<V> Clone for Few<V> {
    fn clone(&self) -> Self {
        Self {
            heads: self.heads,
            at: self.at,
            len: self.len,
            next: self.next,
            block: self.block.clone(),
            older: self.older.clone(),
        }
    }
}

/// The first eight bytes of `name` as one number, the first one highest and zeros after the
/// last: two heads are in the order of their names, and most names are told apart by them.
#[inline]
pub(super) fn head(name: &str) -> u64 {
    let bytes = name.as_bytes();
    let len = bytes.len();
    if let Some(start) = bytes.first_chunk() {
        return u64::from_be_bytes(*start);
    }
    if let (Some(start), Some(end)) = (bytes.first_chunk(), bytes.last_chunk()) {
        // Four to seven bytes: the two halves share the ones in the middle.
        let (start, end) = (u32::from_be_bytes(*start), u32::from_be_bytes(*end));
        return u64::from(start) << 32 | u64::from(end) << (8 * (8 - len));
    }
    let byte = |at: usize| u64::from(bytes[at]) << (56 - 8 * at);
    if len == 0 {
        0
    } else {
        byte(0) | byte(len / 2) | byte(len - 1)
    }
}

impl<V> Default for Few<V> {
    #[inline]
    fn default() -> Self {
        Self {
            heads: [0; FEW],
            at: [(0, 0); FEW],
            len: 0,
            next: 0,
            block: block(),
            older: Vec::new(),
        }
    }
}

impl<V> Few<V> {
    pub(super) fn len(&self) -> usize {
        usize::from(self.len)
    }

    /// How many blocks the names stand in.
    #[cfg(test)]
    pub(super) fn blocks(&self) -> usize {
        self.older.len() + 1
    }

    fn block(&self, number: u8) -> &Block<V> {
        self.older.get(usize::from(number)).unwrap_or(&self.block)
    }

    pub(super) fn entry(&self, index: usize) -> &(String, V) {
        let (block, at) = self.at[index];
        written(self.block(block), at)
    }

    pub(super) fn held(&self, index: usize) -> Held<V> {
        let (block, at) = self.at[index];
        Held::Of(self.block(block).clone(), at)
    }

    /// The indexes of the first [`Self::len`] entries, in the order of the names.
    pub(super) fn order(&self) -> [u8; FEW] {
        let mut order = std::array::from_fn(|index| index as u8);
        order[..self.len()].sort_unstable_by(|&a, &b| {
            let key = |index: u8| (self.heads[usize::from(index)], usize::from(index));
            let ((a, at), (b, bt)) = (key(a), key(b));
            a.cmp(&b)
                .then_with(|| self.entry(at).0.cmp(&self.entry(bt).0))
        });
        order
    }

    /// The index of `name`. The table is short, so the heads are read one after the other.
    #[inline]
    pub(super) fn find(&self, name: &str, head: u64) -> Option<usize> {
        let heads = &self.heads[..self.len()];
        let found = |(index, known): (usize, &u64)| {
            *known == head && {
                let known = self.entry(index).0.as_str();
                known.len() == name.len() && (name.len() <= 8 || known == name)
            }
        };
        heads.iter().enumerate().position(found)
    }

    /// Bind `name`, which has no entry in the table, in a table that is not full.
    pub(super) fn add(&mut self, name: String, head: u64, value: V) {
        let index = self.len();
        self.heads[index] = head;
        self.at[index] = self.write(name, value);
        self.len += 1;
    }

    /// Bind the name at `index` to `value`; the answer is what it was bound to.
    pub(super) fn replace(&mut self, index: usize, name: String, value: V) -> Gone<V> {
        let (block, at) = self.at[index];
        let own = self.older.get_mut(usize::from(block));
        let own = Rc::get_mut(own.unwrap_or(&mut self.block));
        if let Some(old) = own.and_then(|own| own[usize::from(at)].get_mut()) {
            return Gone::Own(std::mem::replace(&mut old.1, value));
        }
        let old = self.held(index);
        self.at[index] = self.write(name, value);
        Gone::Held(old)
    }

    /// Write an entry at a free place. A copy of the table can have filled some since.
    fn write(&mut self, name: String, value: V) -> (u8, u8) {
        let free = |place: &OnceCell<_>| place.get().is_none();
        let next = usize::from(self.next);
        let next = match self.block[next..].iter().position(free) {
            Some(more) => next + more,
            None => {
                self.start_block();
                0
            }
        };
        self.block[next].get_or_init(|| (name, value));
        self.next = next as u8 + 1;
        (self.older.len() as u8, next as u8)
    }

    #[cold]
    fn start_block(&mut self) {
        if self.older.len() > FEW {
            self.forget();
        }
        let full = std::mem::replace(&mut self.block, block());
        self.older.push(full);
    }

    /// Let the older blocks go in which no name of the table stands. At most [`FEW`] stay.
    fn forget(&mut self) {
        let mut stay: Vec<Block<V>> = Vec::with_capacity(FEW + 1);
        let older = std::mem::take(&mut self.older);
        let live = &mut self.at[..usize::from(self.len)];
        for (block, _) in live.iter_mut() {
            *block = older.get(usize::from(*block)).map_or(u8::MAX, |old| {
                let known = stay.iter().position(|new| Rc::ptr_eq(new, old));
                known.unwrap_or_else(|| {
                    stay.push(old.clone());
                    stay.len() - 1
                }) as u8
            });
        }
        let filled = live.iter_mut().filter(|(block, _)| *block == u8::MAX);
        filled.for_each(|(block, _)| *block = stay.len() as u8);
        self.older = stay;
    }

    /// Take out the entry at `index`; the last one comes to its index.
    pub(super) fn remove(&mut self, index: usize) -> Gone<V> {
        let old = self.held(index);
        self.len -= 1;
        self.heads[index] = self.heads[self.len()];
        self.at[index] = self.at[self.len()];
        Gone::Held(old)
    }
}
