// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The integer division trap of the interpreters (docs/errors.md "Integer
//! division trap"): a zero divisor. A compiled build exits 79; an interpreter
//! returns the typed error, and `mind eval` exits 79 on it. `INT_MIN / -1` is
//! `INT_MIN` and `INT_MIN % -1` is 0. Narrow signed widths need no arm: they
//! sit sign-extended in an `i64`, and the declared width wraps the quotient.

use super::EvalError;
use crate::types::DType;

/// Exit status of the trap (`MIND_DIV_TRAP_EXIT_CODE` in `src/mlir/div_trap.rs`).
pub const DIV_TRAP_EXIT_CODE: i32 = 79;

impl EvalError {
    /// Whether this error is the integer division trap.
    pub fn is_div_trap(&self) -> bool {
        matches!(self, EvalError::DivZero)
    }

    /// The error of the initializer of the constant `name`. A division trap stays a trap, with
    /// its exit status.
    pub(super) fn of_const(self, name: &str) -> EvalError {
        if self.is_div_trap() {
            return self;
        }
        EvalError::UnsupportedMsg(format!(
            "const `{name}` initializer is not const-evaluable in the interpreter: {self}"
        ))
    }
}

/// Signed `a / b`: a zero divisor traps, and `INT_MIN / -1` wraps to `INT_MIN`.
pub(crate) fn div(a: i64, b: i64) -> Result<i64, EvalError> {
    match b {
        0 => Err(EvalError::DivZero),
        _ => Ok(a.wrapping_div(b)),
    }
}

/// Signed `a % b` by the same rule: `INT_MIN % -1` is 0.
pub(crate) fn rem(a: i64, b: i64) -> Result<i64, EvalError> {
    match b {
        0 => Err(EvalError::DivZero),
        _ => Ok(a.wrapping_rem(b)),
    }
}

/// `a / b` for the one value `a` of all elements of a tensor and the one value `b`: an integer
/// tensor holds integers, and its elements follow [`div`] at their width.
pub(super) fn fill(a: f64, b: f64, dtype: &DType) -> Result<f64, EvalError> {
    let quotient = || div(a as i64, b as i64);
    match dtype {
        DType::I32 => Ok(f64::from(quotient()? as i32)),
        DType::I64 => Ok(quotient()? as f64),
        _ => Ok(a / b),
    }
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
    fn a_signed_zero_divisor_traps_and_the_minimum_wraps() {
        assert!(matches!(div(7, 0), Err(EvalError::DivZero)));
        assert!(matches!(rem(7, 0), Err(EvalError::DivZero)));
        assert_eq!(div(i64::MIN, -1).unwrap(), i64::MIN);
        assert_eq!(rem(i64::MIN, -1).unwrap(), 0);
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
