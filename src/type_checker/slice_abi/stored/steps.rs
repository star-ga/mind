// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation of numbers alone runs in the type of its place, and no step of it leaves the range
//! of that type: `200 + 100` for a `u8`, `-(3)` for a `u64` and `18446744073709551615 >> 1` for an
//! `i64` are refused at the number or the step (`E2408`). One number that stands alone keeps the
//! rules of its place (`wide`), and a shift to the left takes its low bits.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::types::{Integer, above_i64, integer};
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

/// The value of `node` as 0.10.8 calculated it, in 64 bits, where that is the value of the numbers:
/// no step leaves an `i64`, and a division, a remainder and a shift take no number below 0.
fn exact(node: &Node) -> Option<i128> {
    let word = |n: i128| i64::try_from(n).ok().map(i128::from);
    match node {
        Node::Paren(inner, _) => exact(inner),
        Node::Neg { operand, .. } => word(-exact(operand)?),
        Node::Binary {
            op, left, right, ..
        } => {
            let (a, b) = (exact(left)?, exact(right)?);
            let whole = a >= 0 && b > 0;
            word(match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mul => a.checked_mul(b)?,
                BinOp::Div if whole => a / b,
                BinOp::Mod if whole => a % b,
                _ => return None,
            })
        }
        Node::Bitwise {
            op: BitOp::Shr,
            left,
            right,
            ..
        } => {
            let (a, count) = (exact(left)?, literal(right)?);
            (a >= 0 && (0..8).contains(&count)).then(|| a >> count)
        }
        _ => word(literal(node)?),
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

/// The value of `node` as numbers, and whether each number in it is a value of `int`.
fn math(node: &Node, int: &Integer) -> Option<(i128, bool)> {
    match node {
        Node::Paren(inner, _) => math(inner, int),
        Node::Neg { operand, .. } => {
            // `-128` is one number.
            let (n, each) = math(operand, int)?;
            let one = literal(operand).is_some_and(|n| held(-n, node.span(), int).is_ok());
            Some((n.checked_neg()?, each || one))
        }
        Node::Binary {
            op, left, right, ..
        } => {
            let ((a, one), (b, two)) = (math(left, int)?, math(right, int)?);
            let n = match op {
                BinOp::Add => a.checked_add(b)?,
                BinOp::Sub => a.checked_sub(b)?,
                BinOp::Mul => a.checked_mul(b)?,
                _ => return None,
            };
            Some((n, one && two))
        }
        Node::Bitwise {
            op, left, right, ..
        } => {
            let ((a, one), (b, two)) = (math(left, int)?, math(right, int)?);
            let n = match op {
                BitOp::Shl => a.checked_mul(1i128.checked_shl(u32::try_from(b).ok()?)?)?,
                BitOp::And => a & b,
                BitOp::Or => a | b,
                BitOp::Xor => a ^ b,
                BitOp::Shr => return None,
            };
            Some((n, one && two))
        }
        _ => {
            let n = literal(node)?;
            Some((n, held(n, node.span(), int).is_ok()))
        }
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

    /// Refuse the calculation `value` of numbers alone for the type `ty` of its place, or of the
    /// value beside it, when a step leaves the range. `false`: nothing was refused here.
    pub(super) fn steps(&mut self, value: &Node, ty: &TypeAnn) -> bool {
        let Some(int) = integer(ty).filter(|_| literal(value).is_none()) else {
            return false;
        };
        // A mask is written in the bits of its place, and these operators keep the low bits.
        if self.masked(value, &int) == Some(true) {
            return false;
        }
        let (span, n) = match number(value, &int) {
            Err(Some(stop)) => stop,
            Err(None) if reads_high(value) && (int.signed || int.bits < 64) => {
                self.refuse_over(value, "a calculation", &render_type(ty));
                return true;
            }
            _ => return false,
        };
        // The result is a value of the type, and it is the one that was built: a warning. So is a
        // number below 0 in a place without a sign, the common way to write all bits.
        let result = exact(value);
        let kept = result.is_some_and(|result| held(result, span, &int).is_ok());
        let below = result.filter(|&result| !int.signed && result < 0);
        let ((low, high), ty) = (ends(&int), render_type(ty));
        if let Some(below) = below {
            let message = format!(
                "{below} is no `{ty}` ({low} to {high}): it is built as before, with the bits of \
                 the number below 0, and from 0.11 on this is refused; write `{below} as {ty}`"
            );
            self.report(message, span, VALUE_CHANGE_CODE);
            return true;
        }
        // 0.10.8 calculated in 64 bits and cut to the type: that is the wrapped value, which is
        // the right one by `docs/determinism.md`. A number above an `i64` under `/`, `%` or `>>`
        // of an `i64` had the wrong sign there.
        let high = int.signed && divides(value) && reads_high(value);
        let built = !high && (int.bits == 64 || !divides(value) || kept);
        let plain = math(value, &int).is_some_and(|(n, each)| each && held(n, span, &int).is_ok());
        if built && int.bits == 64 && plain {
            return true;
        }
        if built {
            let message = format!(
                "a step of this calculation of numbers gives {n}, which is no `{ty}` ({low} to \
                 {high}): from 0.11 on this is refused; name another type at a number, as in \
                 `{}u64`, and cast the result",
                n.unsigned_abs().min(u64::MAX.into())
            );
            self.report(message, span, VALUE_CHANGE_CODE);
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
