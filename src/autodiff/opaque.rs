// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Fail-closed check for instructions the reverse pass has no rule for.
//!
//! The engine only walks instructions that define one value through its own
//! `instruction_dst`. A `while`/`for` loop defines its values through
//! `exit_ids`, an `if` through `dst` and `merges`, a call through `dst`; none
//! of those is walked, so a gradient that reached one of their results used to
//! stop there and the caller got an EMPTY or partial map (public issue 412).
//! This module names those instructions and refuses when an upstream gradient
//! reaches a value they define.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::BTreeSet;

use crate::ir::{self, Instr, ValueId};

use super::error::AutodiffError;

/// Refuse when `instr` is one the engine cannot differentiate AND it defines a
/// value of `on_path` (the values on the path from an input to the output). An
/// instruction off that path is left alone: its value never reaches the output,
/// so skipping it cannot change any gradient.
pub(super) fn refuse_if_on_path(
    instr: &Instr,
    on_path: &BTreeSet<ValueId>,
) -> Result<(), AutodiffError> {
    match opaque_defs(instr) {
        Some((construct, defs)) if defs.iter().any(|d| on_path.contains(d)) => {
            Err(AutodiffError::UnsupportedConstruct { construct })
        }
        _ => Ok(()),
    }
}

/// The construct name and every value an instruction defines, for an
/// instruction the engine's own `instruction_dst` does not walk. `None` for an
/// operand-free leaf (no gradient can flow through it) and for an instruction
/// that defines no value. Anything else that defines a value is named by the
/// catch-all arm, so a new IR variant is refused rather than skipped.
fn opaque_defs(instr: &Instr) -> Option<(&'static str, Vec<ValueId>)> {
    match instr {
        #[cfg(feature = "std-surface")]
        Instr::While { exit_ids, .. } => Some(("a while/for loop", exit_ids.clone())),
        #[cfg(feature = "std-surface")]
        Instr::If { dst, merges, .. } => {
            let mut defs = vec![*dst];
            defs.extend(merges.iter().map(|(merge_id, _, _)| *merge_id));
            Some(("an if/else", defs))
        }
        #[cfg(feature = "std-surface")]
        Instr::Region { result, .. } => Some(("a region block", vec![*result])),
        Instr::Call { dst, .. } => Some(("a function call", vec![*dst])),
        // The gradient is zero at each element that these do not read, and the IR
        // has no instruction that writes a part. A whole read does not come here.
        Instr::Index { dst, .. } => Some(("a tensor.index that may leave a part out", vec![*dst])),
        Instr::Slice { dst, .. } => Some(("a tensor.slice that may leave a part out", vec![*dst])),
        Instr::Gather { dst, .. } => Some(("tensor.gather", vec![*dst])),
        // The backward steps: there is no second derivative.
        Instr::ReluGrad { dst, .. } => Some(("relu_grad", vec![*dst])),
        Instr::Conv2dGradInput { dst, .. } => Some(("conv2d_grad_input", vec![*dst])),
        Instr::Conv2dGradFilter { dst, .. } => Some(("conv2d_grad_filter", vec![*dst])),
        // The IR has the name of a parameter and not its type.
        Instr::Param { dst, .. } => Some(("a parameter of the function", vec![*dst])),
        Instr::ConstF64(..) | Instr::ConstDenseTensor { .. } => None,
        #[cfg(feature = "std-surface")]
        Instr::ConstArray { .. } | Instr::ConstStr { .. } => None,
        other => ir::instruction_dst(other)
            .map(|dst| ("an instruction without an autodiff rule", vec![dst])),
    }
}
