// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The operators on bits and the minus of a later payload of 8, 16 or 32 bits (`none_arm::later_sum`). In 0.10
//! it has no width, and from 0.11 on the type of the value that was stored: a shift, a minus and a number
//! with more bits give another value then, so the check warns. A payload that gets a written number below 0
//! is an `i64` in 0.10, and a later `u64` is its type from 0.11 on (E2408).
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::asked::is_length;
use super::counted::{Made, Origin};
use super::held::{How, ends, exact, range};
use super::is_signed;
use super::unheld::{Form, What};
use super::ways::payload_of;
use crate::ast::{BitOp, Node, Span, TypeAnn};
use crate::eval::int_types::Typer;
use crate::eval::int_types::ty::{Int, Ty, generic, payload};

/// The type of a value that is made of such a payload, and where the type comes from.
fn later(ty: &Ty, made: Made) -> Option<(Int, Origin)> {
    let int = ty.int().filter(|int| int.bits() < 64)?;
    Some((int, made.origin().filter(|of| of.waits())?))
}

impl Typer<'_> {
    /// `value` goes into the sum of the `let` at `at`: note each payload that gets a written number below 0.
    /// Is one of them new?
    pub(in crate::eval::int_types) fn note_low_payloads(&mut self, at: Span, value: &Node) -> bool {
        let mut new = false;
        for end in ends(value) {
            let Node::Call { callee, args, .. } = end else {
                continue;
            };
            let (Some(part), [number]) = (payload_of(callee), &args[..]) else {
                continue;
            };
            if range(number).is_some_and(|(low, _)| low < 0) {
                new |= self.mixed.low_payloads.insert((at, part));
            }
        }
        new
    }

    /// `value`, whose payloads are typed (`ways`), goes into the sum of the `let` at `at`: note each payload
    /// that gets a signed value, or one that nothing types. Beside a `u64` it is an `i64` until 0.11. Is
    /// one of them new?
    pub(in crate::eval::int_types) fn note_signed_payloads(
        &mut self,
        at: Span,
        value: &Node,
    ) -> bool {
        let mut signed = Vec::new();
        for end in ends(value) {
            let written = match end {
                Node::Call { callee, args, .. } => payload_of(callee).zip(args.first()),
                _ => None,
            };
            match written {
                Some((part, held)) => {
                    let ty = self.mixed.unheld.ways.payload(held);
                    let low = ty.is_some_and(|ty| is_signed(ty) || *ty == Ty::No);
                    signed.extend((low && !is_length(held)).then_some(part));
                }
                // A sum that a name or a call gives says its payloads itself. It is typed already: a
                // copy gives the type once more.
                None => {
                    let own = self.expr(&mut end.clone());
                    if let (true, Ty::Is(TypeAnn::Generic { args, .. })) = (own.is_sum(), &own) {
                        let parts = args.iter().enumerate();
                        let low = parts.filter(|(_, of)| is_signed(&Ty::of(of)));
                        signed.extend(low.map(|(part, _)| part));
                    }
                }
            }
        }
        let mut new = false;
        for part in signed {
            new |= self.mixed.signed_payloads.insert((at, part));
        }
        new
    }

    /// The type `whole` of the sum of the `let` at `at` with an `i64` for each `u64` that stands beside a
    /// signed value.
    pub(in crate::eval::int_types) fn with_signed_payloads(&self, at: Span, whole: Ty) -> Ty {
        let Ty::Is(TypeAnn::Generic { name, args }) = &whole else {
            return whole;
        };
        let parts = args.iter().enumerate().map(|(part, of)| {
            let signed = self.mixed.signed_payloads.contains(&(at, part));
            match signed && Ty::of(of).int() == Some(Int::U64) {
                true => TypeAnn::ScalarI64,
                false => of.clone(),
            }
        });
        generic(name, parts.collect())
    }

    /// The type `whole` that later values give to the sum of the `let` at `at`, where a payload with such a
    /// number keeps what `first` says of it: it is no `u64`.
    pub(in crate::eval::int_types) fn with_low_payloads(
        &self,
        at: Span,
        first: &Ty,
        whole: Ty,
    ) -> Ty {
        let Ty::Is(TypeAnn::Generic { name, args }) = &whole else {
            return whole;
        };
        let low = |part: usize, of: &TypeAnn| {
            self.mixed.low_payloads.contains(&(at, part)) && Ty::of(of).int() == Some(Int::U64)
        };
        let parts = args.iter().enumerate();
        let parts = parts.map(|(part, of)| match low(part, of) {
            true => payload(first, part).ann(),
            false => of.clone(),
        });
        generic(name, parts.collect())
    }

    /// Does the check read a result of operands with these origins by the type that release 0.11 gives?
    pub(in crate::eval::int_types) fn reads_later(&self, made: [Made; 2]) -> bool {
        let waits = |made: Made| made.origin().is_some_and(Origin::waits);
        self.mixed.unheld.asked() && made.into_iter().any(waits)
    }

    /// `sides` stand beside each other under `op`.
    pub(in crate::eval::int_types) fn unheld_bits(
        &mut self,
        op: BitOp,
        sides: [(&Node, &Ty); 2],
        made: [Made; 2],
    ) {
        let [(left, l), (right, r)] = sides;
        if matches!(op, BitOp::Shl | BitOp::Shr) {
            let Some((int, origin)) = later(l, made[0]) else {
                return;
            };
            let how = How::new(Form::Payload, origin);
            // A count is taken modulo the bits of the type.
            let whole = (left.span().start(), right.span().end());
            match exact(right) {
                Some(n) if (0..i128::from(int.bits())).contains(&n) => {
                    if op == BitOp::Shl {
                        self.mixed.unheld.grows(whole, int, how);
                    }
                }
                _ => self.refuse_unheld((Span::new(whole.0, whole.1), What::Cut), int, &how),
            }
            return;
        }
        for (node, own, ty, made) in [(left, l, r, made[1]), (right, r, l, made[0])] {
            let Some((int, origin)) = later(ty, made) else {
                continue;
            };
            let how = How::new(Form::Payload, origin);
            // `v & 256` is 0 with each width: the value has no bit there.
            let masks = op == BitOp::And && !int.holds(-1);
            let found = self.misfit(node, own, int, false);
            let number = found.filter(|(_, what)| match what {
                What::Number(n) => !masks || *n < 0,
                _ => false,
            });
            if let Some(found) = number {
                self.refuse_unheld(found, int, &how);
            }
        }
    }

    /// The minus at `minus` or the `~` of a value of the type `ty`: no unsigned type holds a number below 0,
    /// and the lowest number of a signed one has no positive number in it.
    pub(in crate::eval::int_types) fn unheld_minus(
        &mut self,
        minus: Option<Span>,
        operand: &Node,
        ty: &Ty,
        made: Made,
    ) {
        let (Some(int), Some(origin)) = (ty.int(), made.origin()) else {
            return;
        };
        if !int.holds(-1) {
            let mut how = How::new(Form::Beside(operand.span()), origin);
            how.part = matches!(operand, Node::FieldAccess { .. });
            // The rule of `-` on a `u64` speaks at this place too: one of the two stands.
            let whole = minus.filter(|_| int == Int::U64 && !how.part);
            let at = whole.unwrap_or(operand.span());
            self.refuse_unheld((at, What::Minus), int, &how);
        } else if let (Some(_), Some((int, _))) = (minus, later(ty, made)) {
            let at = (operand.span().start(), operand.span().end());
            let how = How::new(Form::Payload, origin);
            self.mixed.unheld.grows(at, int, how);
        }
    }
}
