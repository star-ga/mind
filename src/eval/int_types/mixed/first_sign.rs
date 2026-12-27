// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The sign of a name that starts below 0 without a written type, as `let mut n = -1;`, and gets
//! a `u64` later. The text does not say which of the two it is, so what the function asks of it
//! decides (`Ask`), and it has a warning (`kept_signs`) whichever way this goes: where it gets
//! the `u64` when it is an `i64`, and where its sign is seen first when it is a `u64`.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use super::searches::Searches;
use super::{State, any, is_order, mirrored, noted, written};
use crate::ast::{BinOp, BitOp, Literal, Module, Node, Span, TypeAnn};
use crate::eval::int_types::Typer;
use crate::eval::int_types::ty::{Int, Ty};

/// What is asked of such a name. The last one of the list decides.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::eval::int_types) enum Ask {
    /// It is printed, or compared by order: -1 is a number below each other one.
    Shown,
    /// It is shifted or divided: a checksum starts with all bits set.
    Bits,
    /// Whether it is below 0.
    Below,
    /// Whether a `u64` is below it, which is its next value then: -1 is the largest `u64`.
    Least,
    /// Whether it is below 0, and then it gets its first value.
    First,
}

struct Mark {
    /// It starts as `-1`, which has all bits set. Any other start is an `i64`.
    all_ones: bool,
    asked: Option<Ask>,
}

impl Mark {
    fn signed(&self) -> bool {
        !self.all_ones || matches!(self.asked, Some(Ask::Shown | Ask::Below | Ask::First))
    }
}

type Place = (usize, usize);

fn place(of: Span) -> Place {
    (of.start(), of.end())
}

/// A name in an expression whose sign is the one of the mark `of`.
struct Seen {
    of: Span,
    /// It is a `u64` as far as it is known now.
    unsigned: bool,
    /// It is the name of the mark and not a copy.
    own_name: bool,
}

/// The marks by their `let`.
#[derive(Default)]
pub(in crate::eval::int_types) struct Marks {
    of: HashMap<Span, Mark>,
    /// The marks in the value of a `let` without a type, as `let r = n;`.
    copies: HashMap<Span, Vec<Span>>,
    searches: Searches,
    /// Each `u64` that a name which stays an `i64` gets, with the `let` of the name.
    kept: BTreeMap<Place, Span>,
    /// Where the sign of a name that is a `u64` is seen first, by its `let`.
    seen: BTreeMap<Place, Place>,
}

impl Marks {
    /// A new function: nothing is asked yet.
    pub(in crate::eval::int_types) fn start(&mut self, body: &[Node]) {
        self.of.values_mut().for_each(|mark| mark.asked = None);
        self.searches = Searches::of(body);
    }

    pub(in crate::eval::int_types) fn signed(&self, of: &Span) -> bool {
        self.of.get(of).is_some_and(Mark::signed)
    }

    /// Note `ask`. Is the sign another one now? The notes of the other sign are void then.
    fn ask(&mut self, of: Span, ask: Ask) -> bool {
        let Some(mark) = self.of.get_mut(&of) else {
            return false;
        };
        let was = mark.signed();
        mark.asked = mark.asked.max(Some(ask));
        if was == mark.signed() {
            return false;
        }
        self.kept.retain(|_, name| *name != of);
        self.seen.remove(&place(of));
        true
    }
}

impl Typer<'_> {
    pub(in crate::eval::int_types) fn note_mark(&mut self, of: Span, value: &Node) {
        if written(value) == Some(Ordering::Less) {
            let (all_ones, asked) = (is_all_ones(value), None);
            let marks = &mut self.mixed.marks.of;
            marks.entry(of).or_insert(Mark { all_ones, asked });
            return;
        }
        let mut found = Vec::new();
        self.marks_in(value, &mut found);
        if !found.is_empty() {
            let found = found.into_iter().map(|seen| seen.of).collect();
            self.mixed.marks.copies.insert(of, found);
        }
    }

    /// `value`, a `u64`, goes to the name of the `let` at `open`. Does the name stay an `i64`?
    pub(in crate::eval::int_types) fn kept_signed(
        &mut self,
        open: Option<Span>,
        value: &mut Node,
    ) -> bool {
        let Some(of) = open.filter(|of| self.mixed.marks.signed(of)) else {
            return false;
        };
        self.mixed.marks.kept.insert(place(value.span()), of);
        self.cast(value, &TypeAnn::ScalarI64);
        true
    }

    /// The names with a mark that give `node` its sign. A cast says which sign is meant, and
    /// `a & b` mostly has none.
    fn marks_in(&self, node: &Node, found: &mut Vec<Seen>) {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                let Some((bound, (of, _))) = self.bound(name).and_then(|b| Some((b, b.from?)))
                else {
                    return;
                };
                let marks = &self.mixed.marks;
                let copied = marks.copies.get(&of).into_iter().flatten().copied();
                let own = marks.of.contains_key(&of).then_some(of);
                let unsigned = bound.ty.int() == Some(Int::U64);
                let own_name = own.is_some();
                found.extend(own.into_iter().chain(copied).map(|of| Seen {
                    of,
                    unsigned,
                    own_name,
                }));
            }
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.marks_in(inner, found),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                left,
                right,
                ..
            }
            | Node::Bitwise {
                op: BitOp::Or | BitOp::Xor | BitOp::Shl,
                left,
                right,
                ..
            } => {
                self.marks_in(left, found);
                self.marks_in(right, found);
            }
            _ => {}
        }
    }

    /// The sign of `node` is seen here. `None`: that says nothing about the one that is meant.
    pub(in crate::eval::int_types) fn ask_sign(&mut self, node: &Node, ask: Option<Ask>) {
        let mut found = Vec::new();
        self.marks_in(node, &mut found);
        for name in found {
            let of = name.of;
            // `let b = n; if x < b { n = x; }` can be a search too: a copy only has the warning.
            let ask = ask.filter(|ask| name.own_name || *ask != Ask::Shown);
            // An assignment before this line has to know it too.
            self.again |= ask.is_some_and(|ask| self.mixed.marks.ask(of, ask));
            let marks = &mut self.mixed.marks;
            if name.unsigned && !marks.signed(&of) {
                let seen = marks.seen.entry(place(of));
                seen.or_insert(place(node.span()));
            }
        }
    }

    /// What `left op right` asks of its sides.
    pub(in crate::eval::int_types) fn ask_sides(
        &mut self,
        op: BinOp,
        left: (&Node, &Ty),
        right: (&Node, &Ty),
    ) {
        for ((side, _), (other, of), seen) in [(left, right, op), (right, left, mirrored(op))] {
            let ask = match (written(other), seen) {
                (_, BinOp::Div | BinOp::Mod) => Ask::Bits,
                // `at == -1` asks whether the search found nothing.
                (Some(Ordering::Less), BinOp::Eq | BinOp::Ne) => Ask::Shown,
                _ if !is_order(op) => return,
                (Some(Ordering::Less), _) | (Some(Ordering::Equal), BinOp::Lt | BinOp::Ge) => {
                    Ask::Below
                }
                _ => Ask::Shown,
            };
            let unsigned = of.int() == Some(Int::U64);
            let search = self.mixed.marks.searches.asks(side, unsigned);
            self.ask_sign(side, Some(search.unwrap_or(ask)));
        }
    }
}

/// Is `node` written as `-1`?
fn is_all_ones(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_all_ones(inner),
        Node::Neg { operand, .. } => matches!(**operand, Node::Lit(Literal::Int(1), _)),
        _ => false,
    }
}

/// Each place for the warning about a name with a first value below 0 that gets a `u64`, and
/// whether the name stays an `i64`.
pub(crate) fn kept_signs(module: &Module) -> Vec<(Span, bool)> {
    let asks = |node: &Node| {
        matches!(node, Node::Let { ann: None, value, .. }
            if written(value) == Some(Ordering::Less))
    };
    if !module.items.iter().any(|item| any(item, &asks)) {
        return Vec::new();
    }
    let asked = |at: usize| any(&module.items[at], &asks);
    let marks = noted(module, &asked, State::default()).marks;
    let kept = marks.kept.into_keys().map(|at| (at, true));
    let seen = marks.seen.into_values().map(|at| (at, false));
    kept.chain(seen)
        .map(|((start, end), signed)| (Span::new(start, end), signed))
        .collect()
}
