// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The calculations whose value changes in release 0.11.
//!
//! Now `a & b` of 8 or 16 bits asks for no width, like a literal, and a read of a collection of std
//! is an `i64`. Release 0.11 gives them the type of the operands and of the element. Here a module is
//! typed by both rules, and the types of each calculation are compared: one that has another type
//! then, which does not hold each result, is noted. With the release `Types::next` is always true,
//! and this file goes.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cell::Cell;
use std::collections::BTreeMap;

use super::asked::has_other_integers;
use super::held::ends;
use super::{State, noted};
use crate::ast::{BitOp, Module, Node, Span};
use crate::eval::int_types::Typer;
use crate::eval::int_types::ty::{Int, Ty, element};
use crate::type_checker::nerve_walk::any;

mod both;

type Place = (usize, usize);

fn place(node: &Node) -> Place {
    (node.span().start(), node.span().end())
}

/// What one typing of a module says of its nodes.
#[derive(Default)]
pub(in crate::eval::int_types) struct Types {
    /// The check asks: a lowering keeps nothing.
    asked: bool,
    /// The rules of release 0.11 hold.
    next: bool,
    /// A value has another type by these rules.
    differs: Cell<bool>,
    /// The pass over a body that runs. The last one counts, and in it the first type of a node.
    pub(in crate::eval::int_types) pass: usize,
    types: BTreeMap<Place, (usize, Ty)>,
    /// The bits of the written type of the place that takes a value, and whether it is a cast.
    places: BTreeMap<Place, (u32, bool)>,
}

impl Types {
    /// The types of each node by the rules that hold now.
    pub(super) fn asking() -> Self {
        Self {
            asked: true,
            ..Self::default()
        }
    }

    /// What holds `now`, or from release 0.11 on: `then`.
    pub(in crate::eval::int_types) fn by_release<T>(&self, now: T, then: T) -> T {
        self.differs.set(true);
        if self.next { then } else { now }
    }

    fn note(&mut self, node: &Node, ty: &Ty) {
        let new = (self.pass, ty.clone());
        let old = self.types.entry(place(node)).or_insert_with(|| new.clone());
        if old.0 != self.pass {
            *old = new;
        }
    }

    /// `value` goes into a place of `bits` bits, or into such a cast.
    pub(in crate::eval::int_types) fn placed(&mut self, value: &Node, bits: u32, cast: bool) {
        if self.asked {
            let all = ends(value).into_iter();
            let all = all.map(|end| (place(end), (bits, cast)));
            self.places.extend(all);
        }
    }

    pub(super) fn of(&self, node: &Node) -> Ty {
        let found = self.types.get(&place(node));
        found.map_or(Ty::No, |(_, ty)| ty.clone())
    }

    /// The integer type of `node`, or of the elements of an array, when it has fewer than 64 bits
    /// or no sign.
    fn int(&self, node: &Node) -> Option<Int> {
        let ty = self.of(node);
        let int = ty.int().or_else(|| element(ty).int());
        int.filter(|int| *int != Int::Wide)
    }
}

impl Typer<'_> {
    /// Keep the type `ty` of `node`, and for an assignment the type of its variable.
    pub(in crate::eval::int_types) fn note_type(&mut self, node: &Node, ty: &Ty) {
        if !self.mixed.types.asked {
            return;
        }
        let target = match node {
            Node::Assign { name, .. } => self.bound(name).map(|bound| bound.ty.clone()),
            _ => None,
        };
        let ty = target.as_ref().unwrap_or(ty);
        self.mixed.types.note(node, ty);
    }
}

/// A calculation with another value in release 0.11.
pub(crate) struct NextValue {
    pub(crate) span: Span,
    /// The operand that has another type then, and the name of that type.
    pub(crate) operand: Span,
    pub(crate) ty: String,
    /// A variable of that type in its place gives one value in both releases.
    pub(crate) typed: bool,
    /// The operand is an `i64` now: such a variable takes it with a cast.
    pub(crate) wide: bool,
    /// The variable without a written type that takes the result or is the operand and gets another
    /// value later, and the place of its first value. It has the type of that value then.
    pub(crate) variable: Option<(String, Span)>,
    /// That variable is the operand.
    pub(crate) own: bool,
    /// The place around it has fewer than 64 bits and refuses an `i64`.
    pub(crate) small: bool,
}

/// Can the call of `callee` give another type? These functions of std read a collection, or give
/// back the one that they changed.
fn reads(callee: &str) -> bool {
    let name = callee.rsplit(['.', ':']).next().unwrap_or(callee);
    matches!(
        name,
        "vec_get" | "vec_push" | "map_insert" | "map_insert_str"
    ) || matches!(
        name,
        "map_get" | "map_get_str" | "map_value_at" | "map_key_at"
    )
}

/// The calculations of `module`, whose text is `src`, that have another value in release 0.11.
pub(crate) fn next_values(module: &Module, src: &str) -> Vec<NextValue> {
    let asks = |node: &Node| match node {
        Node::Bitwise { op, .. } => !matches!(op, BitOp::Shl | BitOp::Shr),
        Node::Call { callee, .. } => reads(callee),
        _ => false,
    };
    let asked = |at: usize| any(&module.items[at], &asks);
    // Only such a function is typed here: every other one pays for this walk alone.
    if !has_other_integers(src) || !(0..module.items.len()).any(asked) {
        return Vec::new();
    }
    let typed = |next: bool| {
        let types = Types {
            next,
            ..Types::asking()
        };
        let state = State {
            types,
            ..State::default()
        };
        noted(module, &asked, state).types
    };
    let now = typed(false);
    if !now.differs.get() {
        return Vec::new();
    }
    both::compared(module, now, typed(true))
}
