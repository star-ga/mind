// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The sum of a closed form, and the two halves of a number of rounds. The rounds of `LO..HI`
//! are `HI - LO` as 64 bits without a sign, up to `2^64 - 1`, also where the bounds are signed:
//! `/ 2` and `% 2` of a signed value are wrong from `2^63`.

use super::super::comptime::eval_const_i64;
use super::super::scev::AffineSum;
use super::{bin, int};
use crate::ast::{BinOp, Node, Span};

/// Branchless ring-exact `A * Σi + B * n`, `n = hi - lo`, with the value of
/// [`crate::opt::scev::closed_form_i64`]. `n` has 64 bits without a sign, also for signed
/// bounds, so `Σi` is `lo * n + half(n) * (n - 1 + odd(n))`. Where `lo` is 0 or 1, `n` and
/// `p = lo + (hi - 1)` fit the type of the bounds, and `Σi` is `n * p / 2`.
pub(super) fn build_symbolic_sum(affine: &AffineSum, sp: Span) -> Node {
    let lo = &affine.lo;
    let hi = &affine.hi;
    let a = &affine.a;
    let b = &affine.b;

    // n = hi - lo
    let n = || bin(BinOp::Sub, hi.clone(), lo.clone(), sp);
    let sum_i = match eval_const_i64(lo) {
        Some(0 | 1) => {
            // n * p / 2 = (n / 2) * p + (n % 2) * (p / 2)
            let p = || {
                let last = bin(BinOp::Sub, hi.clone(), int(1, sp), sp);
                bin(BinOp::Add, lo.clone(), last, sp)
            };
            bin(
                BinOp::Add,
                bin(BinOp::Mul, bin(BinOp::Div, n(), int(2, sp), sp), p(), sp),
                bin(
                    BinOp::Mul,
                    bin(BinOp::Mod, n(), int(2, sp), sp),
                    bin(BinOp::Div, p(), int(2, sp), sp),
                    sp,
                ),
                sp,
            )
        }
        _ => {
            let other = bin(
                BinOp::Add,
                bin(BinOp::Sub, n(), int(1, sp), sp),
                odd(n(), sp),
                sp,
            );
            bin(
                BinOp::Add,
                bin(BinOp::Mul, lo.clone(), n(), sp),
                bin(BinOp::Mul, half(n(), sp), other, sp),
                sp,
            )
        }
    };
    // A * Σi + B * n
    bin(
        BinOp::Add,
        bin(BinOp::Mul, a.clone(), sum_i, sp),
        bin(BinOp::Mul, b.clone(), n(), sp),
        sp,
    )
}

/// `(x >> 1) & MAX`: half of `x` without a sign, for an `x` of each sign.
#[cfg(feature = "std-surface")]
pub(super) fn half(x: Node, sp: Span) -> Node {
    use crate::ast::BitOp;
    bits(
        BitOp::And,
        bits(BitOp::Shr, x, int(1, sp), sp),
        int(i64::MAX, sp),
        sp,
    )
}

/// `x & 1`.
#[cfg(feature = "std-surface")]
pub(super) fn odd(x: Node, sp: Span) -> Node {
    bits(crate::ast::BitOp::And, x, int(1, sp), sp)
}

#[cfg(feature = "std-surface")]
fn bits(op: crate::ast::BitOp, left: Node, right: Node, span: Span) -> Node {
    Node::Bitwise {
        op,
        left: Box::new(left),
        right: Box::new(right),
        span,
    }
}

/// Without the std surface no type is known and no loop is replaced ([`super::LoopTypes`]): the
/// syntax tree has no operation on bits there.
#[cfg(not(feature = "std-surface"))]
pub(super) fn half(x: Node, sp: Span) -> Node {
    bin(BinOp::Div, x, int(2, sp), sp)
}

/// `x % 2`, see [`half`].
#[cfg(not(feature = "std-surface"))]
pub(super) fn odd(x: Node, sp: Span) -> Node {
    bin(BinOp::Mod, x, int(2, sp), sp)
}
