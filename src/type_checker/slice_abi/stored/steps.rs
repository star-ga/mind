// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation of numbers alone runs in the type of its place and wraps there, as integers do
//! (`docs/determinism.md`): a step of it is never refused. Where the mathematical result of the
//! whole does not fit, `200 + 100` for a `u8`, it has a warning (a later release refuses it). A
//! number above an `i64` under `>>` is read as its low 64 bits in a place with a written type, with
//! a warning until release 0.11 (E2408); under `/`, `%` or an order it is E2408 now, as in 0.10.8.
//! One number that stands alone keeps the rules of its place (`wide`).
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::types::{Integer, Ty, above_i64, integer};
use super::wide::{LITERAL_RANGE_CODE, radix};
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::doc::render_type;

/// Why a calculation has no number: it is not made of numbers alone, or this step at the span
/// gives a number that the type does not hold.
type Stop = Option<(Span, i128)>;

fn ends(int: &Integer) -> (i128, i128) {
    let top = 1i128 << (int.bits - u32::from(int.signed));
    (if int.signed { -top } else { 0 }, top - 1)
}

/// `n`, the value of the step at `span`, when the type holds it.
fn held(n: i128, span: Span, int: &Integer) -> Result<i128, Stop> {
    let (low, high) = ends(int);
    match (low..=high).contains(&n) {
        true => Ok(n),
        false => Err(Some((span, n))),
    }
}

/// The number of a literal, also in parentheses.
fn literal(node: &Node) -> Option<i128> {
    match node {
        Node::Paren(inner, _) => literal(inner),
        Node::Lit(Literal::Int(n), _) => Some(match above_i64(node) {
            true => i128::from(*n as u64),
            false => i128::from(*n),
        }),
        _ => None,
    }
}

/// The number below 0 that `node` is, as `-1` or as `0 - 1`; `true` for the second one.
fn below_zero(node: &Node) -> Option<(i128, bool)> {
    match node {
        Node::Paren(inner, _) => below_zero(inner),
        Node::Neg { operand, .. } => Some((-literal(operand)?, false)),
        Node::Binary {
            op: BinOp::Sub,
            left,
            right,
            ..
        } if literal(left) == Some(0) => Some((-literal(right)?, true)),
        _ => None,
    }
}

/// Does the rule of one number judge `node`? `0 - 1` in a type without a sign is all of its bits
/// and says so. `-1` there gets the warning of a calculation, when half of the range holds it, and
/// each number in 64 bits, for those wrap by definition.
fn is_one(node: &Node, int: &Integer) -> bool {
    let cut = |n: i128| int.bits < 64 && n < -(1i128 << (int.bits - 1));
    below_zero(node).is_some_and(|(n, zero)| zero || int.signed || cut(n))
}

fn number(node: &Node, int: &Integer) -> Result<i128, Stop> {
    if let Some(n) = literal(node) {
        return held(n, node.span(), int);
    }
    match node {
        Node::Paren(inner, _) => number(inner, int),
        // The minus is a part of the number: `-128` is an `i8`.
        Node::Neg { operand, span } => {
            let n = literal(operand).map_or_else(|| number(operand, int), Ok)?;
            held(-n, *span, int)
        }
        // `0 - 128` is the number that is written, as `-128` is.
        Node::Binary {
            op: BinOp::Sub,
            left,
            right,
            span,
        } if literal(left) == Some(0) && literal(right).is_some() => {
            held(-literal(right).unwrap_or(0), *span, int)
        }
        Node::Binary {
            op,
            left,
            right,
            span,
        } => {
            // A name or a call on either side, and this is no calculation of numbers alone: it
            // has the type of that value, so no step of it is judged against this one. Both
            // sides are asked first, for a number in front of a name is not alone either.
            let (a, b) = (number(left, int), number(right, int));
            if matches!(a, Err(None)) || matches!(b, Err(None)) {
                return Err(None);
            }
            let (a, b) = (a?, b?);
            let n = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a.checked_mul(b).ok_or(None)?,
                // The smallest number divided by -1 wraps (docs/determinism.md).
                BinOp::Div if int.signed && b == -1 && a == ends(int).0 => a,
                BinOp::Div => a.checked_div(b).ok_or(None)?,
                BinOp::Mod => a.checked_rem(b).ok_or(None)?,
                _ => return Err(None),
            };
            held(n, *span, int)
        }
        Node::Bitwise {
            op: op @ (BitOp::Shl | BitOp::Shr),
            left,
            right,
            ..
        } => {
            let count = literal(right).ok_or(None)?.rem_euclid(i128::from(int.bits));
            // `<<` gives the same low bits for both readings of a number above an `i64`.
            let mask = literal(left).filter(|_| *op == BitOp::Shl);
            let n = mask.map_or_else(|| number(left, int), Ok)?;
            Ok(match op {
                BitOp::Shr => n >> count,
                _ => low_bits(n << count, int),
            })
        }
        _ => Err(None),
    }
}

/// Is there a division, a remainder or a shift to the right in `node`? Only those read the bits
/// that a narrower type cuts, so without one 0.10.8 gave the wrapped value of the type.
fn divides(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => divides(inner),
        Node::Binary {
            op, left, right, ..
        } => matches!(op, BinOp::Div | BinOp::Mod) || divides(left) || divides(right),
        Node::Bitwise {
            op, left, right, ..
        } => *op == BitOp::Shr || divides(left) || divides(right),
        _ => false,
    }
}

/// The mathematical value of `node`; `None` where it is not the one that wrapping steps give.
fn math(node: &Node) -> Option<i128> {
    match node {
        Node::Paren(inner, _) => math(inner),
        Node::Neg { operand, .. } => math(operand)?.checked_neg(),
        Node::Binary {
            op, left, right, ..
        } => {
            let (a, b) = (math(left)?, math(right)?);
            match op {
                BinOp::Add => a.checked_add(b),
                BinOp::Sub => a.checked_sub(b),
                BinOp::Mul => a.checked_mul(b),
                BinOp::Div if a >= 0 && b > 0 => Some(a / b),
                BinOp::Mod if a >= 0 && b > 0 => Some(a % b),
                _ => None,
            }
        }
        Node::Bitwise {
            op, left, right, ..
        } => {
            let (a, b) = (math(left)?, math(right)?);
            let count = u32::try_from(b).ok().filter(|count| *count < 128);
            match op {
                BitOp::Shl => a.checked_mul(1i128.checked_shl(count?)?),
                BitOp::Shr => (a >= 0).then_some(a >> count?),
                BitOp::And => Some(a & b),
                BitOp::Or => Some(a | b),
                BitOp::Xor => Some(a ^ b),
            }
        }
        _ => literal(node),
    }
}

/// Does a step of `node` read the sign of a number above the largest `i64`? Its other operand can
/// be a value: `9223372036854775808 >> n`.
fn reads_high(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => reads_high(inner),
        Node::Bitwise {
            op, left, right, ..
        } => match op {
            BitOp::Shr => above_i64(left) || reads_high(left),
            BitOp::Shl => reads_high(left),
            _ => reads_high(left) || reads_high(right),
        },
        Node::Binary { left, right, .. } => reads_high(left) || reads_high(right),
        _ => false,
    }
}

fn low_bits(n: i128, int: &Integer) -> i128 {
    let (whole, (_, high)) = (1i128 << int.bits, ends(int));
    let n = n.rem_euclid(whole);
    if n > high { n - whole } else { n }
}

impl Stores<'_> {
    /// Is `node` made of numbers with `+ - * & | ^ <<` alone, each decimal one a value of the type?
    /// `Some(true)`: and one of them is written as a mask, in base 16, 8 or 2.
    fn masked(&self, node: &Node, int: &Integer) -> Option<bool> {
        let both = |a: &Node, b: &Node| Some(self.masked(a, int)? | self.masked(b, int)?);
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.masked(inner, int),
            Node::Lit(Literal::Int(_), span) => {
                let text = self.src.get(span.start()..span.end()).unwrap_or_default();
                let mask = radix(text).is_some();
                (mask || held(literal(node)?, *span, int).is_ok()).then_some(mask)
            }
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                left,
                right,
                ..
            } => both(left, right),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::And | BitOp::Or | BitOp::Xor,
                left,
                right,
                ..
            } => both(left, right),
            _ => None,
        }
    }

    /// Is `value` a calculation with a mask that keeps the low bits of the type `ty`?
    pub(super) fn mask_step(&self, value: &Node, ty: &TypeAnn) -> bool {
        integer(ty).is_some_and(|int| self.masked(value, &int) == Some(true))
    }

    /// Report the calculation `value` of numbers alone for the type `ty` of its place, or of the
    /// value beside it, when a step leaves the range. `false`: nothing was said here. `keeps`: the
    /// place takes the low bits of a number above the largest `i64`, with a warning until 0.11.
    pub(super) fn steps(&mut self, value: &Node, ty: &TypeAnn, keeps: bool) -> bool {
        let of = ty;
        let Some(int) = integer(ty).filter(|_| literal(value).is_none()) else {
            return false;
        };
        if is_one(value, &int) {
            return false;
        }
        // A mask is written in the bits of its place, and these operators keep the low bits.
        if self.masked(value, &int) == Some(true) {
            return false;
        }
        let (span, n) = match number(value, &int) {
            Err(Some(stop)) => stop,
            Err(None) if reads_high(value) && (int.signed || int.bits < 64) => {
                if !(keeps && self.cut_store(value, &Ty::High, of)) {
                    self.refuse_over(value, "a calculation", &render_type(ty));
                }
                return true;
            }
            _ => return false,
        };
        let ((low, high), ty) = (ends(&int), render_type(ty));
        // A number above an `i64` had the wrong sign under `/`, `%` and `>>`.
        if !(int.signed && divides(value) && reads_high(value)) {
            let result = math(value);
            if result.is_some_and(|result| held(result, span, &int).is_ok()) {
                if keeps {
                    self.high_and_right(value, of);
                }
                return true;
            }
            // An order, `/` and `%` read the sign of the result, which such a number changes.
            if !keeps && (int.signed || int.bits < 64) && self.decimal_over(value) {
                self.refuse_over(value, "a calculation", &ty);
                return true;
            }
            let written = match result.filter(|&result| !int.signed && result < 0) {
                // No literal is below the smallest `i64`.
                Some(below) if below < i64::MIN.into() => format!("`{}`", low_bits(below, &int)),
                Some(below) => format!("`{below} as {ty}`"),
                None => format!(
                    "another type at a number, as in `{}u64`, and cast the result",
                    n.unsigned_abs().min(u64::MAX.into())
                ),
            };
            let message = format!(
                "this calculation of numbers gives {n}, which is no `{ty}` ({low} to {high}): it \
                 wraps, as before, and from 0.11 on this is refused; write {written}"
            );
            self.report(message, span, VALUE_CHANGE_CODE);
            return true;
        }
        if let Some(bits) = self.over(value, 0).filter(|found| found.bits) {
            self.high_bits(bits.at, bits.number, &ty);
            return true;
        }
        if keeps && self.cut_store(value, &Ty::High, of) {
            return true;
        }
        let message = format!(
            "a calculation of numbers alone has the type of its place: {n} is no `{ty}` ({low} to \
             {high}); name another type at a number, as in `{}u64`, and cast the result",
            n.unsigned_abs().min(u64::MAX.into())
        );
        self.report(message, span, LITERAL_RANGE_CODE);
        true
    }
}
