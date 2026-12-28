// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The operators on bits and the minus of a later payload of 8, 16 or 32 bits (`none_arm::later_sum`). In 0.10
//! it has no width, and from 0.11 on the type of the value that was stored: a shift, a minus and a number
//! with more bits give another value then, so the check warns.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::counted::{Made, Origin};
use super::held::{How, exact};
use super::unheld::{Form, What};
use crate::ast::{BitOp, Node, Span};
use crate::eval::int_types::Typer;
use crate::eval::int_types::ty::{Int, Ty};

/// The type of a value that is made of such a payload, and where the type comes from.
fn later(ty: &Ty, made: Made) -> Option<(Int, Origin)> {
    let int = ty.int().filter(|int| int.bits() < 64)?;
    Some((int, made.origin().filter(|of| of.waits())?))
}

impl Typer<'_> {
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

    /// The minus (`minus`) or the `~` of a value of the type `ty`: no unsigned type holds a number below 0,
    /// and the lowest number of a signed one has no positive number in it.
    pub(in crate::eval::int_types) fn unheld_minus(
        &mut self,
        minus: bool,
        operand: &Node,
        ty: &Ty,
        made: Made,
    ) {
        let (Some(int), Some(origin)) = (ty.int(), made.origin()) else {
            return;
        };
        if !int.holds(-1) {
            let how = How::new(Form::Beside(operand.span()), origin);
            self.refuse_unheld((operand.span(), What::Minus), int, &how);
        } else if let (true, Some((int, _))) = (minus, later(ty, made)) {
            let at = (operand.span().start(), operand.span().end());
            let how = How::new(Form::Payload, origin);
            self.mixed.unheld.grows(at, int, how);
        }
    }
}
