// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The integer division trap of the interpreters (docs/errors.md "Integer
//! division trap"): `x / 0`, `x % 0`, i64 `INT_MIN / -1` and `INT_MIN % -1`.
//! A compiled build exits 79; an interpreter returns the typed error, and
//! `mind eval` exits 79 on it. Unsigned operands trap only on a zero divisor.
//! Narrow signed widths need no arm: they sit sign-extended in an `i64`.

use super::EvalError;

/// Exit status of the trap (`MIND_DIV_TRAP_EXIT_CODE` in `src/mlir/div_trap.rs`).
pub const DIV_TRAP_EXIT_CODE: i32 = 79;

impl EvalError {
    /// Whether this error is the integer division trap.
    pub fn is_div_trap(&self) -> bool {
        matches!(self, EvalError::DivZero | EvalError::DivOverflow)
    }
}

fn signed_trap(a: i64, b: i64) -> Result<(), EvalError> {
    match (a, b) {
        (_, 0) => Err(EvalError::DivZero),
        (i64::MIN, -1) => Err(EvalError::DivOverflow),
        _ => Ok(()),
    }
}

/// Signed `a / b` under the trap rule.
pub(crate) fn div(a: i64, b: i64) -> Result<i64, EvalError> {
    signed_trap(a, b).map(|()| a / b)
}

/// Signed `a % b` under the trap rule.
pub(crate) fn rem(a: i64, b: i64) -> Result<i64, EvalError> {
    signed_trap(a, b).map(|()| a % b)
}

/// Unsigned `a / b` over the i64 bit patterns of `u64` values.
pub(crate) fn udiv(a: i64, b: i64) -> Result<i64, EvalError> {
    (a as u64)
        .checked_div(b as u64)
        .map(|q| q as i64)
        .ok_or(EvalError::DivZero)
}

/// Unsigned `a % b` over the i64 bit patterns of `u64` values.
pub(crate) fn urem(a: i64, b: i64) -> Result<i64, EvalError> {
    (a as u64)
        .checked_rem(b as u64)
        .map(|r| r as i64)
        .ok_or(EvalError::DivZero)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signed_edges_trap_and_neighbours_do_not() {
        assert!(matches!(div(7, 0), Err(EvalError::DivZero)));
        assert!(matches!(rem(7, 0), Err(EvalError::DivZero)));
        assert!(matches!(div(i64::MIN, -1), Err(EvalError::DivOverflow)));
        assert!(matches!(rem(i64::MIN, -1), Err(EvalError::DivOverflow)));
        assert_eq!(div(i64::MIN, 1).unwrap(), i64::MIN);
        assert_eq!(div(i64::MIN + 1, -1).unwrap(), i64::MAX);
        assert_eq!(div(7, -1).unwrap(), -7);
        assert_eq!(rem(i64::MIN, 1).unwrap(), 0);
        assert_eq!(rem(-7, 3).unwrap(), -1);
    }

    #[test]
    fn unsigned_traps_only_on_a_zero_divisor() {
        assert!(matches!(udiv(7, 0), Err(EvalError::DivZero)));
        assert!(matches!(urem(7, 0), Err(EvalError::DivZero)));
        // u64::MAX / u64::MAX: the divisor bits are -1 as an i64, and it is
        // an ordinary unsigned division, not the signed MIN / -1 edge.
        assert_eq!(udiv(-1, -1).unwrap(), 1);
        assert_eq!(udiv(i64::MIN, -1).unwrap(), 0);
        assert_eq!(urem(i64::MIN, -1).unwrap(), i64::MIN);
        assert_eq!(udiv(-1, 2).unwrap(), i64::MAX);
    }
}
