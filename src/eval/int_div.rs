// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! W2-trap for the interpreters: the integer division rule of
//! docs/determinism.md section 1 and docs/errors.md "Integer division trap".
//!
//! `x / 0` and `x % 0` trap, and so do i64 `INT_MIN / -1` and `INT_MIN % -1`.
//! A compiled build (MLIR or native) ends the process with exit status 79
//! ([`DIV_TRAP_EXIT_CODE`]); an interpreter has no process to end, so its trap
//! is the typed [`EvalError`] of the same event, and `mind eval` exits with
//! the same status on it. Unsigned operands trap only on a zero divisor.
//!
//! The tree evaluator and the IR interpreter both divide through this module,
//! so no engine keeps its own table of the edges. The narrow signed widths
//! need no arm: the interpreters hold an `i8`/`i16`/`i32` value sign-extended
//! in an `i64`, so `MIN / -1` of a narrow width is an ordinary `i64` division
//! that the binding then wraps back to `MIN`, as the compiled builds do.

use super::EvalError;

/// Process exit status of the division trap in a compiled build. Mirror of
/// `MIND_DIV_TRAP_EXIT_CODE` in `src/mlir/div_trap.rs` and `nb_div_trap_code`
/// in `examples/mindc_mind/main.mind`.
pub const DIV_TRAP_EXIT_CODE: i32 = 79;

impl EvalError {
    /// Whether this error is the integer division trap (zero divisor or
    /// `INT_MIN / -1`), which ends a compiled program with
    /// [`DIV_TRAP_EXIT_CODE`].
    pub fn is_div_trap(&self) -> bool {
        matches!(self, EvalError::DivZero | EvalError::DivOverflow)
    }
}

/// The trap an `i64` division by `b` of `a` raises, if any.
fn signed_trap(a: i64, b: i64) -> Option<EvalError> {
    if b == 0 {
        Some(EvalError::DivZero)
    } else if a == i64::MIN && b == -1 {
        Some(EvalError::DivOverflow)
    } else {
        None
    }
}

/// Signed `a / b` under the trap rule.
pub(crate) fn div(a: i64, b: i64) -> Result<i64, EvalError> {
    signed_trap(a, b).map_or(Ok(a / b), Err)
}

/// Signed `a % b` under the trap rule.
pub(crate) fn rem(a: i64, b: i64) -> Result<i64, EvalError> {
    signed_trap(a, b).map_or(Ok(a % b), Err)
}

/// Unsigned `a / b`: traps only on a zero divisor. Operands are the raw i64
/// bit patterns of the `u64` values.
pub(crate) fn udiv(a: i64, b: i64) -> Result<i64, EvalError> {
    (a as u64)
        .checked_div(b as u64)
        .map(|q| q as i64)
        .ok_or(EvalError::DivZero)
}

/// Unsigned `a % b`: traps only on a zero divisor.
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
