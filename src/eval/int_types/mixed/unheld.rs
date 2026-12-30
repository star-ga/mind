// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number or a value that the type of its place does not hold, where no program wrote that type: beside
//! a value made of a `u64` counter (`counted`), beside and in a payload whose type a later value gives, and
//! in a variable that has the type of its first value. Its low bits would be another number, without a
//! word. A value of another type in such a variable is a warning until 0.11: `b = (b + w) % 256` is right.
//! What a place holds stands in `held`.
//!
//! Every other counter is an `i64`, so `i * 1000` with `for i in 0..n` and an `n: u8` is right. A value of
//! a declared narrow type keeps its rules.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, HashMap};

use super::asked::is_length;
use super::counted::{Made, Origin, is_arithmetic};
use super::held::{How, ends, exact, range};
use super::ways::Ways;
use crate::ast::{BinOp, Node, Span, TypeAnn};
use crate::eval::int_types::ty::{Int, Ty, arith, element, int_of, payload};
use crate::eval::int_types::{Bound, Typer};
use crate::type_checker::binop_display;

/// What does not fit.
#[derive(Clone)]
pub(crate) enum What {
    Number(i128),
    /// A number under a comparison: the answer is right, and one for each value of the type.
    Compared(i128),
    /// A value of this type.
    Type(String),
    /// A payload whose type nothing says.
    Unknown,
    /// The minus in front of the place.
    Minus,
    /// A difference that can be below 0. It wraps by the rule of its type: a warning.
    Below,
    /// A result that can need more bits, in a place that has them: a warning too.
    Cut,
}

/// What to write in place of it.
#[derive(Clone)]
pub(crate) enum Form {
    /// A cast of the operand at `other`, which stands on the left of `op` or on the right of `this`.
    Operand {
        this: Span,
        other: Span,
        op: &'static str,
        left: bool,
    },
    /// A cast of the argument or the element at this place.
    Beside(Span),
    /// The type at the `let` of the variable.
    Let,
    /// A cast of the other payload.
    Payload,
}

/// A refused place, and the type that does not hold it.
#[derive(Clone)]
pub(crate) struct Unheld {
    pub(crate) span: Span,
    pub(crate) what: What,
    pub(crate) ty: String,
    pub(crate) form: Form,
    pub(crate) origin: Origin,
    /// The place is a part of a tuple or of a sum: 0.10.8 refused two types there.
    pub(crate) part: bool,
}

/// The places of the functions that are typed, and of the pass that runs.
#[derive(Default)]
pub(crate) struct Places {
    /// The type check asks: a lowering notes nothing.
    pub(super) asked: bool,
    pub(super) kept: BTreeMap<(usize, usize), Unheld>,
    pass: BTreeMap<(usize, usize), Unheld>,
    /// The calculations with a later payload whose result can need more bits.
    grown: BTreeMap<(usize, usize), (Int, How)>,
    /// The `let` of each variable that gets a value made of a counter or of a later payload.
    made: HashMap<Span, Origin>,
    /// The ends of the values that go into a sum.
    pub(super) ways: Ways,
}

impl Places {
    pub(in crate::eval::int_types) fn asked(&self) -> bool {
        self.asked
    }

    /// A pass over the body of a function begins: a later value may have given another type.
    pub(crate) fn pass(&mut self) {
        self.pass.clear();
        self.grown.clear();
        self.ways.clear();
    }

    /// The last pass over the body is done. A calculation that no place of the same type takes shows the
    /// value that is cut.
    pub(crate) fn keep(&mut self) {
        for (at, (int, how)) in std::mem::take(&mut self.grown) {
            self.note((Span::new(at.0, at.1), What::Cut), int, &how);
        }
        self.kept.append(&mut self.pass);
    }

    /// The calculation at `whole` in the type `int` can need more bits.
    pub(super) fn grows(&mut self, whole: (usize, usize), int: Int, how: How) {
        self.grown.retain(|at, _| at.0 < whole.0 || whole.1 < at.1);
        self.grown.insert(whole, (int, how));
    }

    fn note(&mut self, (span, what): (Span, What), int: Int, how: &How) {
        // A default of 64 bits keeps its type in each release.
        if how.origin == Origin::Default && int.bits() == 64 {
            return;
        }
        let place = Unheld {
            span,
            what,
            ty: name_of(int),
            form: how.form.clone(),
            origin: how.origin,
            part: how.part,
        };
        let at = (span.start(), span.end());
        self.pass.entry(at).or_insert(place);
    }

    fn forget_sum(&mut self, value: &Node) {
        match value {
            Node::Paren(inner, _) => self.forget_sum(inner),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                left,
                right,
                ..
            } => {
                for side in [left, right] {
                    let at = (side.span().start(), side.span().end());
                    let mixed = |place: &Unheld| {
                        let of = (&place.what, &place.form);
                        place.ty == "u64" && matches!(of, (What::Type(_), Form::Operand { .. }))
                    };
                    if self.pass.get(&at).is_some_and(mixed) {
                        self.pass.remove(&at);
                    }
                    self.forget_sum(side);
                }
            }
            _ => {}
        }
    }

    /// What the variable of the `let` at `at` gets later, when no program wrote the type of it.
    pub(crate) fn made_later(&self, at: Span) -> Option<Origin> {
        self.made.get(&at).copied()
    }
}

/// The name of an integer type.
pub(super) fn name_of(int: Int) -> String {
    let sign = if int.holds(-1) { "i" } else { "u" };
    format!("{sign}{}", int.bits())
}

impl Typer<'_> {
    pub(super) fn refuse_unheld(&mut self, found: (Span, What), int: Int, how: &How) {
        self.mixed.unheld.note(found, int, how);
    }

    /// `sides` stand beside each other under `op`, and `made` says which of them is made of a counter.
    pub(in crate::eval::int_types) fn unheld_operand(
        &mut self,
        op: BinOp,
        sides: [(&Node, &Ty); 2],
        made: [Made; 2],
    ) {
        for (at, beside) in [(0, 1), (1, 0)] {
            let ((node, own), (other, ty)) = (sides[at], sides[beside]);
            let Some(origin) = made[beside].origin() else {
                continue;
            };
            // An `i64` is what a counter always was: a value beside it keeps its rules.
            let Some(int) = ty.int().filter(|int| *int != Int::Wide) else {
                continue;
            };
            if int == Int::U64 && is_length(node) {
                continue;
            }
            let first = beside == 0;
            let below = op == BinOp::Sub
                && !int.holds(-1)
                && *own == Ty::Lit
                && exact(node).is_some_and(|n| n > 0 || !first);
            let below = below.then(|| (node.span(), What::Below));
            // The result has the wider type of the two, and of two that are equally wide the left one.
            let result = match is_arithmetic(op) {
                true => arith(sides[0].1.clone(), sides[1].1.clone()).int(),
                false => None,
            };
            // The variable never comes to a number that its type does not hold: a loop has no end.
            let stays = !is_arithmetic(op)
                && matches!(made[beside], Made::OfVariable(_))
                && int != Int::U64;
            let form = match (stays, origin) {
                (true, Origin::Payload) => Form::Payload,
                (true, _) => Form::Let,
                _ => Form::Operand {
                    this: node.span(),
                    other: other.span(),
                    op: binop_display(&op),
                    left: first,
                },
            };
            let lost = |own: Int| match result {
                Some(result) => [int, own]
                    .iter()
                    .any(|one| result.join(*one) != Some(result)),
                None => stays && int.join(own) != Some(int),
            };
            let found = match own.int() {
                Some(own) if lost(own) => Some((node.span(), What::Type(name_of(own)))),
                Some(_) if result.is_some_and(|result| result != int) => None,
                Some(_) => self.misfit_way(node, own, int),
                None => self.misfit(node, own, int, false),
            };
            let found = found.map(|(at, what)| match what {
                What::Number(n) if !stays && !is_arithmetic(op) => (at, What::Compared(n)),
                what => (at, what),
            });
            let how = How::new(form, origin);
            if let Some(found) = found.or(below) {
                self.refuse_unheld(found, int, &how);
            } else if origin.waits()
                && result == Some(int)
                && int.bits() < 64
                && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
            {
                let whole = (sides[0].0.span().start(), sides[1].0.span().end());
                self.mixed.unheld.grows(whole, int, how);
            }
        }
        for ((node, own), made) in sides.into_iter().zip(made) {
            let typed = ends(node).into_iter().find(|end| range(end).is_none());
            let (Some(origin), Some(int), Some(typed)) = (made.origin(), own.int(), typed) else {
                continue;
            };
            if let Some(found) = self.misfit_way(node, own, int) {
                let how = How::new(Form::Beside(typed.span()), origin);
                self.refuse_unheld(found, int, &how);
            }
        }
    }

    /// `value` goes into an `i64`. The bits of a sum of a `u64` and an `i64` are right there: no calculation
    /// and no comparison reads its sign before.
    pub(in crate::eval::int_types) fn unheld_placed(&mut self, value: &Node, place: &TypeAnn) {
        if int_of(place) == Some(Int::Wide) && !self.mixed.unheld.pass.is_empty() {
            self.mixed.unheld.forget_sum(value);
        }
        if let Some(int) = int_of(place) {
            self.mixed.types.placed(value, int.bits(), false);
            self.unheld_cut(value, int);
        }
    }

    /// `value` goes into a place of the type `place`: one with no more bits than the calculation cuts nothing.
    pub(in crate::eval::int_types) fn unheld_cut(&mut self, value: &Node, place: Int) {
        if self.mixed.unheld.grown.is_empty() {
            return;
        }
        for end in ends(value) {
            // The pass has written the cast to the type of the operands.
            let end = match end {
                Node::As { expr, ty, .. } if int_of(ty).is_some_and(|int| int.bits() < 64) => expr,
                end => end,
            };
            let (first, last) = match end {
                Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                    (left, right)
                }
                Node::Neg { operand, .. } => (operand, operand),
                _ => continue,
            };
            let at = (first.span().start(), last.span().end());
            let grown = self.mixed.unheld.grown.remove(&at);
            if let Some((int, how)) = grown.filter(|(int, _)| place.bits() > int.bits()) {
                self.refuse_unheld((end.span(), What::Cut), int, &how);
            }
        }
    }

    /// `value` of the type `ty` goes into the variable `target`.
    pub(in crate::eval::int_types) fn unheld_assign(
        &mut self,
        target: &Bound,
        value: &Node,
        ty: &Ty,
        made: Made,
    ) {
        if let (Some((at, 0)), Some(origin)) = (target.from, made.origin()) {
            if let std::collections::hash_map::Entry::Vacant(place) =
                self.mixed.unheld.made.entry(at)
            {
                place.insert(origin);
                self.again = true;
            }
        }
        // The variable has 64 bits now, and those of the payload from 0.11 on.
        if target.unwritten.is_some_and(Origin::waits) {
            self.unheld_cut(value, Int::Wide);
        }
        // The payload of a sum that says it later is judged with the type of all its values.
        if target.from.is_some() && target.later.is_none() {
            let origin = target.unwritten.unwrap_or(Origin::First);
            let how = How::new(Form::Let, origin);
            // A variable that starts at a written -1 and gets a `u64` has a warning (`first_sign`).
            let how = match target.open {
                Some(_) => how,
                None => how.with_wide(),
            };
            self.unheld_into(value, ty, &target.ty, &how);
        }
    }

    /// `value` goes into an element of `list` of the type `of`, which is made of a counter.
    pub(in crate::eval::int_types) fn unheld_element(
        &mut self,
        value: &Node,
        ty: &Ty,
        of: &Ty,
        made: Made,
    ) {
        if let Some(origin) = made.origin() {
            let how = How::new(Form::Let, origin);
            self.unheld_into(value, ty, &element(of.clone()), &how);
        }
    }

    /// `value` stands in for the payload of `sum`: `o.unwrap_or(value)`.
    pub(in crate::eval::int_types) fn unheld_or(
        &mut self,
        value: &Node,
        ty: &Ty,
        sum: &Ty,
        made: Made,
    ) {
        if let Some(origin) = made.origin() {
            self.unheld_into(
                value,
                ty,
                &payload(sum, 0),
                &How::new(Form::Payload, origin),
            );
        }
    }

    /// The payloads in `value` of the type `ty`, which goes into a name of the type `place`.
    /// The result is `ty` with the integer types that hold the number of each end of `value`.
    pub(in crate::eval::int_types) fn unheld_payload(
        &mut self,
        value: &Node,
        ty: &Ty,
        place: &Ty,
    ) -> Ty {
        let own = self.each_way(value, ty);
        let how = How::new(Form::Payload, Origin::Payload).with_wide();
        self.unheld_into(value, ty, place, &how);
        own
    }

    /// `value` of the type `ty` starts a name without a written type: a number on one way has the type
    /// that the other ones give.
    pub(in crate::eval::int_types) fn unheld_start(
        &mut self,
        value: &Node,
        ty: &Ty,
        origin: Option<Origin>,
    ) {
        if let Some(origin) = origin {
            self.unheld_into(value, ty, ty, &How::new(Form::Let, origin));
        }
    }
}
