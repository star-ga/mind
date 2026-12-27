// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number or a value that the type of its place does not hold, where no program wrote that type: beside
//! a value made of a counter (`counted`), which has the type of the bounds, beside and in a payload whose
//! type a later value gives, and in a variable that has the type of its first value. Its low bits would
//! be another number, without a word. What a place holds stands in `held`.
//!
//! A counter was an `i64` for a long time, so `i * 1000` with `for i in 0..n` and an `n: u8` stands in
//! programs. A value of a declared narrow type keeps its rules.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, HashMap};

use super::counted::{Made, Origin, is_arithmetic};
use super::held::{How, ends, exact, range};
use crate::ast::{BinOp, Node, Span, TypeAnn};
use crate::eval::int_types::decls::Declared;
use crate::eval::int_types::ty::{Int, Ty, arith, element, int_of, payload};
use crate::eval::int_types::{Bound, Typer};
use crate::type_checker::binop_display;

/// What does not fit.
#[derive(Clone)]
pub(crate) enum What {
    Number(i128),
    /// A value of this type.
    Type(String),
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
}

impl Places {
    pub(super) fn asked(&self) -> bool {
        self.asked
    }

    /// A pass over the body of a function begins: a later value may have given another type.
    pub(crate) fn pass(&mut self) {
        self.pass.clear();
        self.grown.clear();
    }

    /// The last pass over the body is done.
    pub(crate) fn keep(&mut self) {
        self.kept.append(&mut self.pass);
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
    pub(super) fn refuse_unheld(&mut self, (span, what): (Span, What), int: Int, how: &How) {
        let ty = name_of(int);
        let at = (span.start(), span.end());
        let place = Unheld {
            span,
            what,
            ty,
            form: how.form.clone(),
            origin: how.origin,
        };
        self.mixed.unheld.pass.entry(at).or_insert(place);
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
            let how = How::new(form, origin);
            if let Some(found) = found.or(below) {
                self.refuse_unheld(found, int, &how);
            } else if origin == Origin::Payload
                && result == Some(int)
                && int.bits() < 64
                && matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul)
            {
                let whole = (sides[0].0.span().start(), sides[1].0.span().end());
                self.mixed.unheld.grown.insert(whole, (int, how));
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
        if self.mixed.unheld.grown.is_empty() || int_of(place).is_none_or(|int| int.bits() < 64) {
            return;
        }
        for end in ends(value) {
            // The pass has written the cast to the type of the operands.
            let end = match end {
                Node::As { expr, ty, .. } if int_of(ty).is_some_and(|int| int.bits() < 64) => expr,
                end => end,
            };
            let Node::Binary { left, right, .. } = end else {
                continue;
            };
            let at = (left.span().start(), right.span().end());
            if let Some((int, how)) = self.mixed.unheld.grown.get(&at).cloned() {
                self.refuse_unheld((end.span(), What::Cut), int, &how);
            }
        }
    }

    /// The bounds of a range: the counter has the type of the one that is no literal.
    pub(in crate::eval::int_types) fn unheld_bound(
        &mut self,
        start: (&Node, &Ty),
        end: (&Node, &Ty),
    ) {
        if !self.mixed.unheld.asked {
            return;
        }
        for ((node, own), (other, ty), left) in [(start, end, false), (end, start, true)] {
            let Some(int) = ty.int().filter(|int| *int != Int::Wide) else {
                continue;
            };
            // `mixed_range` reads a number below 0 beside a `u64` as it is.
            if *own != Ty::Lit || int == Int::U64 && exact(node).is_some_and(|n| n < 0) {
                continue;
            }
            if let Some(found) = self.misfit(node, own, int, false) {
                let (this, other, op) = (node.span(), other.span(), "..");
                let form = Form::Operand {
                    this,
                    other,
                    op,
                    left,
                };
                self.refuse_unheld(found, int, &How::new(form, Origin::Counter));
            }
        }
    }

    /// The minus of a value of the type `ty`: no unsigned type holds a number below 0.
    pub(in crate::eval::int_types) fn unheld_minus(&mut self, operand: &Node, ty: &Ty, made: Made) {
        let int = ty.int().filter(|int| !int.holds(-1));
        if let (Some(int), Some(origin)) = (int, made.origin()) {
            let how = How::new(Form::Beside(operand.span()), origin);
            self.refuse_unheld((operand.span(), What::Minus), int, &how);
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

    /// The values `nodes` have one type, and `made` says which of them are made of a counter.
    pub(in crate::eval::int_types) fn unheld_beside(
        &mut self,
        nodes: &[&Node],
        types: &[Ty],
        made: &[Made],
    ) {
        for beside in 0..nodes.len() {
            let Some(origin) = made[beside].origin() else {
                continue;
            };
            let how = How::new(Form::Beside(nodes[beside].span()), origin);
            for at in (0..nodes.len()).filter(|at| *at != beside) {
                self.unheld_into(nodes[at], &types[at], &types[beside], &how);
            }
        }
    }

    /// The arguments of a generic function that stand for one type parameter have one type.
    pub(in crate::eval::int_types) fn unheld_arguments(
        &mut self,
        found: &Declared,
        args: &[Node],
        types: &[Ty],
        made: &[Made],
    ) {
        if made.iter().all(|made| made.origin().is_none()) {
            return;
        }
        for name in &found.type_params {
            let is = |at: &usize| matches!(found.params.get(*at), Some(TypeAnn::Named(of)) if of == name);
            let all: Vec<usize> = (0..args.len()).filter(is).collect();
            let nodes: Vec<&Node> = all.iter().map(|at| &args[*at]).collect();
            let types: Vec<Ty> = all.iter().map(|at| types[*at].clone()).collect();
            let made: Vec<Made> = all.iter().map(|at| made[*at]).collect();
            self.unheld_beside(&nodes, &types, &made);
        }
    }

    /// The payloads in `value` of the type `ty`, which goes into a name of the type `place`.
    pub(in crate::eval::int_types) fn unheld_payload(&mut self, value: &Node, ty: &Ty, place: &Ty) {
        let how = How::new(Form::Payload, Origin::Payload).with_wide();
        self.unheld_into(value, ty, place, &how);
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
