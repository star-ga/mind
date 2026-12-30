// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Rules on the literal fields of one instruction, at every nesting depth.
//!
//! A convolution stride is not 0, and a `Gather` axis is not negative. A `Sum`
//! or `Mean` axis may be negative: it counts from the last axis, as in the
//! language, and the lowering checks it against the rank. The MIND twin is
//! `m3r_operand_rules` in tools/mic3_reader/m3r_strict.mind.

use super::IrVerifyError;
use crate::ir::{Instr, has_bodies, instr_bodies};

/// Check the literal fields of `instr`, the record `instr_index` of its stream.
#[inline]
pub(crate) fn check_literals(instr_index: usize, instr: &Instr) -> Result<(), IrVerifyError> {
    // Four kinds have a rule, and a walk asks for each record.
    let has_rule = matches!(
        instr,
        Instr::Conv2d { .. }
            | Instr::Conv2dGradInput { .. }
            | Instr::Conv2dGradFilter { .. }
            | Instr::Gather { .. }
    );
    if !has_rule {
        debug_assert!(check_literals_of_kind(instr_index, instr).is_ok());
        return Ok(());
    }
    check_literals_of_kind(instr_index, instr)
}

fn check_literals_of_kind(instr_index: usize, instr: &Instr) -> Result<(), IrVerifyError> {
    let zero = |h: &usize, w: &usize| *h == 0 || *w == 0;
    let message = match instr {
        #[rustfmt::skip]
        Instr::Conv2d { stride_h, stride_w, .. } if zero(stride_h, stride_w) => {
            "conv2d strides must be positive"
        },
        #[rustfmt::skip]
        Instr::Conv2dGradInput { stride_h, stride_w, .. } if zero(stride_h, stride_w) => {
            "conv2d_grad_input strides must be positive"
        },
        #[rustfmt::skip]
        Instr::Conv2dGradFilter { stride_h, stride_w, .. } if zero(stride_h, stride_w) => {
            "conv2d_grad_filter strides must be positive"
        },
        Instr::Gather { axis, .. } if *axis < 0 => "axis must be non-negative",
        _ => return Ok(()),
    };
    Err(IrVerifyError::InvalidOperand {
        instr_index,
        message: message.to_string(),
    })
}

/// [`check_literals`] for each record of the streams inside `instrs`. The
/// records of `instrs` itself are the caller's.
pub(crate) fn check_nested_literals(instrs: &[Instr]) -> Result<(), IrVerifyError> {
    let with_body = instrs.iter().filter(|instr| has_bodies(instr));
    for body in with_body.flat_map(instr_bodies) {
        for (instr_index, instr) in body.iter().enumerate() {
            check_literals(instr_index, instr)?;
        }
        check_nested_literals(body)?;
    }
    Ok(())
}
