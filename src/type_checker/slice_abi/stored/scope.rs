// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The list of the names in scope. A walk asks it at each node what a name is bound to, and whether some name
//! has a type of 64 bits (`whole`). So it knows the last place of each name and counts the names with such a
//! type: no question reads the whole list of a long function.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::Ty;
use super::{addresses, foreign};
use crate::ast::Node;
use crate::scope_map::ScopeMap;

#[cfg(test)]
mod tests;

pub(super) struct Bound {
    name: String,
    /// The place of the name around it that it hides.
    hidden: Option<usize>,
    pub(super) ty: Ty,
    /// The type stands in the source, so an assignment has to fit it.
    pub(super) written: bool,
    /// The value, when the source fixes it: an immutable `let` that nothing assigns.
    pub(super) constant: Option<foreign::Constant>,
    /// What a number holds.
    pub(super) held: addresses::Held,
    /// The value, when it is a list, a `Some`, an `Ok` or an `Err` of written numbers (`parts`).
    pub(super) literal: Option<Node>,
    /// The value has 64 bits, although its parts have fewer: see [`super::Stores::widthless`].
    pub(super) widthless: bool,
    /// The type with 64 bits of a value that is made of a counter: see `whole`. [`Names::mark`] alone
    /// writes it.
    whole: Option<Ty>,
    /// A map or a set gives the value: see [`super::Stores::of_map`].
    pub(super) of_map: bool,
    /// A list in the source gives the value, so the name holds its elements: see
    /// [`super::Stores::is_table`].
    pub(super) table: bool,
}

impl Bound {
    fn name(&self) -> &str {
        #[cfg(test)]
        tests::READ.with(|read| read.set(read.get() + 1));
        &self.name
    }

    pub(super) fn whole(&self) -> Option<&Ty> {
        #[cfg(test)]
        tests::READ.with(|read| read.set(read.get() + 1));
        self.whole.as_ref()
    }
}

/// The names in scope, the one that was bound last at the end.
#[derive(Default)]
pub(super) struct Names {
    all: Vec<Bound>,
    /// The place in `all` of the last one that has the name.
    last: ScopeMap<usize>,
    /// How many of `all` have a `whole`.
    marked: usize,
}

impl Names {
    pub(super) fn len(&self) -> usize {
        self.all.len()
    }

    pub(super) fn bind(&mut self, name: &str, ty: Ty, written: bool) {
        let hidden = self.last.insert(name.to_string(), self.all.len());
        self.all.push(Bound {
            name: name.to_string(),
            hidden,
            ty,
            written,
            constant: None,
            held: addresses::Held::Number,
            literal: None,
            widthless: false,
            whole: None,
            of_map: false,
            table: false,
        });
    }

    /// The place of the last one that has the name `name`.
    pub(super) fn place(&self, name: &str) -> Option<usize> {
        self.last.get(name).copied()
    }

    pub(super) fn get(&self, name: &str) -> Option<&Bound> {
        self.place(name).map(|at| &self.all[at])
    }

    pub(super) fn get_mut(&mut self, name: &str) -> Option<&mut Bound> {
        self.place(name).map(|at| &mut self.all[at])
    }

    /// The name that was bound last.
    pub(super) fn newest(&mut self) -> &mut Bound {
        self.all.last_mut().expect("the name just bound")
    }

    /// Whether a name in scope has a `whole`.
    pub(super) fn has_whole(&self) -> bool {
        self.marked > 0
    }

    /// The last one with the name `name` has 64 bits, as `whole` says, when its own type is another one.
    pub(super) fn mark(&mut self, name: &str, whole: Ty) {
        let Some(bound) = self.get_mut(name) else {
            return;
        };
        let whole = (bound.ty != whole).then_some(whole);
        let (new, old) = (whole.is_some(), bound.whole.is_some());
        bound.whole = whole;
        self.marked = self.marked + usize::from(new) - usize::from(old);
    }

    /// The end of a scope that began with `len` names.
    pub(super) fn truncate(&mut self, len: usize) {
        while self.all.len() > len {
            let Some(gone) = self.all.pop() else { return };
            self.marked -= usize::from(gone.whole.is_some());
            match gone.hidden {
                Some(at) => drop(self.last.insert(gone.name, at)),
                None => drop(self.last.remove(gone.name())),
            }
        }
    }
}
