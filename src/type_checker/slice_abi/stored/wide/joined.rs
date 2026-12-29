// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The operators whose two operands are one type.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::types::Integer;
use super::literal_range::limits;
use crate::ast::{BinOp, BitOp};

/// An operator whose operands are one type, and what a number outside of that type does there.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Joined {
    Compared,
    /// Compared by `<`, `<=`, `>` or `>=`.
    Ordered,
    Calculated(BinOp),
    Bits,
}

impl Joined {
    pub(super) fn of(op: BinOp) -> Joined {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                Joined::Calculated(op)
            }
            BinOp::Eq | BinOp::Ne => Joined::Compared,
            _ => Joined::Ordered,
        }
    }

    pub(super) fn compares(self) -> bool {
        matches!(self, Joined::Compared | Joined::Ordered)
    }

    pub(super) fn of_bits(op: &BitOp) -> Option<Joined> {
        (!matches!(op, BitOp::Shl | BitOp::Shr)).then_some(Joined::Bits)
    }

    /// Whether the result with the number `number`, on the right when `right`, is right although
    /// `of` does not hold the number. Beside an unsigned value `u + -1` is a subtraction.
    pub(super) fn keeps(self, number: i128, right: bool, of: Integer) -> bool {
        let below = number < 0 && !of.signed;
        let taken = below && -number <= limits(of).1;
        match self {
            Joined::Compared | Joined::Ordered | Joined::Bits => true,
            Joined::Calculated(BinOp::Mod) => !below,
            Joined::Calculated(BinOp::Div) => !below && right,
            Joined::Calculated(BinOp::Add) => taken,
            Joined::Calculated(BinOp::Sub) => taken && right,
            Joined::Calculated(_) => false,
        }
    }
}
