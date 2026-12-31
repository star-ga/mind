// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of `abs`, `min`, `max`, `clamp`, `pow` and `gcd` of integers is an `i64`.
//!
//! No line declares these functions (docs/number-functions.md), so their result had no type here and
//! each place took it: `let a: u8 = max(n, 2);` kept the low bits of a large `n` without a word.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{Ty, integer};
use super::{Stores, Want};
use crate::ast::{Node, TypeAnn};
use crate::type_checker::resolve::float_args::number_fn;

impl Stores<'_> {
    /// The type of the call `callee(args)`, whose arguments have the types `types`: `None` for
    /// another function, for floats, and where the place `want` holds the result: that of written
    /// numbers, or each argument. A power is larger than its arguments, and so are `abs` and `gcd` of
    /// the smallest number of a signed type: 128 for an `i8`.
    pub(super) fn number_result(
        &self,
        callee: &str,
        (args, types): (&[Node], &[Ty]),
        want: Option<Want>,
    ) -> Option<Ty> {
        let function = number_fn(callee)?;
        let whole = |ty: &Ty| match ty {
            Ty::Int => true,
            Ty::Is(ty) | Ty::Free(ty) => integer(ty).is_some(),
            _ => false,
        };
        if types.is_empty() || !types.iter().all(whole) {
            return None;
        }
        let place = want.map(|want| want.ty).filter(|ty| integer(ty).is_some());
        let numbers: Option<Vec<i64>> = args.iter().map(|arg| self.bare_number(arg)).collect();
        let held = match numbers {
            Some(numbers) => written(function, &numbers)
                .is_some_and(|value| place.is_none_or(|place| in_range(value, place))),
            None => {
                // The smallest number of a signed type has no positive twin in it.
                let turns = matches!(function, "abs" | "gcd");
                let mut both = args.iter().zip(types);
                function != "pow" && both.all(|(arg, ty)| self.held_by(place, turns, arg, ty))
            }
        };
        (!held).then_some(Ty::Is(TypeAnn::ScalarI64))
    }

    /// Does `place` hold the argument `arg` of the type `ty`, and without its sign too where the
    /// function `turns` it? Without a place: is it of less than 64 bits, or a number that the source
    /// writes?
    fn held_by(&self, place: Option<&TypeAnn>, turns: bool, arg: &Node, ty: &Ty) -> bool {
        match (place, ty) {
            (Some(place), Ty::Is(ty) | Ty::Free(ty)) => {
                integer(place).zip(integer(ty)).is_some_and(|(place, ty)| {
                    place.holds(ty) && !(turns && ty.signed && place.bits == ty.bits)
                })
            }
            (Some(place), _) => match self.bare_number(arg) {
                Some(number) => {
                    let turned = number.checked_abs().filter(|_| turns).unwrap_or(number);
                    in_range(number, place) && in_range(turned, place)
                }
                None => !turns && self.constant_fits(arg, place),
            },
            (None, Ty::Is(ty) | Ty::Free(ty)) => {
                integer(ty).is_some_and(|int| int.bits < 64 && !(turns && int.signed))
            }
            (None, _) => true,
        }
    }
}

/// The value of the number function `function` of numbers that the source writes; `None` where an
/// `i64` does not hold it.
fn written(function: &str, numbers: &[i64]) -> Option<i64> {
    match (function, numbers) {
        ("abs", [x]) => x.checked_abs(),
        ("min", [a, b]) => Some(*a.min(b)),
        ("max", [a, b]) => Some(*a.max(b)),
        ("clamp", [x, low, high]) => Some(*x.max(low).min(high)),
        ("pow", [base, exponent]) => base.checked_pow(u32::try_from(*exponent).ok()?),
        ("gcd", [a, b]) => {
            let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
            while b != 0 {
                (a, b) = (b, a % b);
            }
            i64::try_from(a).ok()
        }
        _ => None,
    }
}

/// Is `number` a value of the integer type `ty`?
fn in_range(number: i64, ty: &TypeAnn) -> bool {
    integer(ty).is_some_and(|int| {
        let top = 1i128 << (int.bits - u32::from(int.signed));
        let low = if int.signed { -top } else { 0 };
        (low..top).contains(&i128::from(number))
    })
}
