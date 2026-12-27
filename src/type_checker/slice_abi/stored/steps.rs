// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation of numbers alone runs in the type of its place, and no step of it leaves the range
//! of that type: `(200 + 100) / 2` for a `u8`, `-(3)` for a `u64` and `18446744073709551615 >> 1` for an
//! `i64` are refused at the number or the step (`E2408`). In a place of a written type a sum, a
//! difference or a product keeps its low bits, with a warning (`literal_place`); a later release
//! refuses it. One number that stands alone keeps the rules of its place (`wide`), and a shift to
//! the left takes its low bits.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::types::{Integer, above_i64, integer};
use super::wide::LITERAL_RANGE_CODE;
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};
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

/// Is `node` one number, also with its minus? The rules of a literal judge it.
fn is_one(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_one(inner),
        Node::Neg { operand, .. } => literal(operand).is_some(),
        _ => literal(node).is_some(),
    }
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
            let (a, b) = (number(left, int)?, number(right, int)?);
            let n = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a.checked_mul(b).ok_or(None)?,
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
            let n = number(left, int)?;
            Ok(match op {
                BitOp::Shr => n >> count,
                _ => low_bits(n << count, int),
            })
        }
        _ => Err(None),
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

/// Is `node` a sum, a difference or a product of numbers alone? Its low bits are the ones of the
/// whole number, whatever step leaves the range. So are those of a quotient of two numbers that
/// `int` holds.
fn keeps_low_bits(node: &Node, int: &Integer) -> bool {
    match node {
        Node::Paren(inner, _) => keeps_low_bits(inner, int),
        Node::Neg { operand, .. } => literal(operand).is_some(),
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul,
            left,
            right,
            ..
        } => keeps_low_bits(left, int) && keeps_low_bits(right, int),
        Node::Binary {
            op: BinOp::Div,
            left,
            right,
            ..
        } => number(left, int).is_ok() && number(right, int).is_ok(),
        _ => literal(node).is_some(),
    }
}

/// Where a calculation of numbers alone stands.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum At {
    /// In a place of a written type: a sum keeps the low bits there, and `literal_place` warns.
    Place,
    /// Beside a value. One of 32 bits makes the calculation an `i64`, and `u + (0 - 1)` of an
    /// unsigned value is a subtraction.
    Beside,
    /// Where no type is written.
    Open,
}

fn low_bits(n: i128, int: &Integer) -> i128 {
    let (whole, (_, high)) = (1i128 << int.bits, ends(int));
    let n = n.rem_euclid(whole);
    if n > high { n - whole } else { n }
}

impl Stores<'_> {
    /// Refuse the calculation `value` of numbers alone for the type `ty` of its place, or of the
    /// value beside it, when a step leaves the range. `false`: nothing was refused here.
    pub(super) fn steps(&mut self, value: &Node, ty: &TypeAnn, at: At) -> bool {
        let Some(int) = integer(ty).filter(|_| !is_one(value)) else {
            return false;
        };
        let (span, n) = match number(value, &int) {
            Err(Some(stop)) => stop,
            Err(None) if reads_high(value) && (int.signed || int.bits < 64) => {
                self.refuse_over(value, "a calculation", &render_type(ty));
                return true;
            }
            _ => return false,
        };
        let taken = match at {
            At::Place => true,
            At::Beside => n < 0 && !int.signed,
            At::Open => false,
        };
        if at == At::Beside && int.bits == 32 || taken && keeps_low_bits(value, &int) {
            return false;
        }
        let ((low, high), ty) = (ends(&int), render_type(ty));
        let message = format!(
            "a calculation of numbers alone has the type of its place: {n} is no `{ty}` ({low} to \
             {high}); name another type at a number, as in `{}u64`, and cast the result",
            n.unsigned_abs().min(u64::MAX.into())
        );
        self.report(message, span, LITERAL_RANGE_CODE);
        true
    }
}
