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

// Part of the MIND project (Machine Intelligence Native Design).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::ir::{self, BinOp, IRModule, Instr, ValueId};
use crate::types::{DType, ShapeDim};

use super::shapes::{self, ValueType};
use super::{error::AutodiffError, opaque, rules};

/// Result of a differentiation run.
#[derive(Debug, Clone)]
pub struct GradientResult {
    /// Gradient IR that includes the primal computation followed by gradient ops.
    pub gradient_module: IRModule,
    /// Gradients keyed by the primal value they differentiate.
    pub gradients: BTreeMap<ValueId, ValueId>,
}

/// Entry point for generating gradient IR from a public MIND IR module.
pub fn differentiate_function(
    module: &IRModule,
    fn_name: &str,
) -> Result<GradientResult, AutodiffError> {
    differentiate_with_options(module, fn_name, GradientOptions::default())
}

/// Options controlling gradient emission.
#[derive(Debug, Clone, Copy)]
pub struct GradientOptions {
    /// When true, run IR verification on both the primal and gradient modules.
    pub verify_gradients: bool,
}

impl Default for GradientOptions {
    fn default() -> Self {
        Self {
            verify_gradients: true,
        }
    }
}

/// Entry point for generating gradient IR from a public MIND IR module with
/// configuration.
pub fn differentiate_with_options(
    module: &IRModule,
    fn_name: &str,
    opts: GradientOptions,
) -> Result<GradientResult, AutodiffError> {
    if fn_name != "main" {
        return Err(AutodiffError::FunctionNotFound(fn_name.to_string()));
    }

    let outputs: Vec<ValueId> = module
        .instrs
        .iter()
        .filter_map(|instr| match instr {
            Instr::Output(id) => Some(*id),
            _ => None,
        })
        .collect();

    // Gradients are taken w.r.t. the function's RESULT — its final Output. A
    // proper `fn main() -> T { ...; result }` emits exactly one Output (`result`).
    // Script-mode programs additionally export every top-level `let` binding as an
    // Output; those are auxiliary, so the trailing expression (the last Output in
    // program order) is the differentiation target.
    let output = match outputs.as_slice() {
        [] => return Err(AutodiffError::MissingOutput),
        [single] => *single,
        multiple => *multiple.last().expect("non-empty slice has a last element"),
    };

    if opts.verify_gradients {
        ir::verify_module(module).map_err(|e| AutodiffError::Verification(e.to_string()))?;
    }

    let mut builder = GradientBuilder::new(module);
    builder.refuse_opaque(output)?;
    builder.seed_output(output);
    builder.propagate_gradients()?;
    let mut result = builder.finish();

    canonicalize_gradients(&mut result);
    if opts.verify_gradients {
        ir::verify_module(&result.gradient_module)
            .map_err(|e| AutodiffError::Verification(e.to_string()))?;
    }

    Ok(result)
}

fn canonicalize_gradients(result: &mut GradientResult) {
    let gradient_outputs: BTreeSet<ValueId> = result.gradients.values().copied().collect();

    for root in &gradient_outputs {
        result.gradient_module.instrs.push(Instr::Output(*root));
    }

    crate::opt::ir_canonical::canonicalize_module(&mut result.gradient_module);

    result.gradient_module.instrs.retain(|instr| {
        if let Instr::Output(id) = instr {
            if gradient_outputs.contains(id) {
                return false;
            }
        }
        true
    });
}

struct GradientBuilder<'a> {
    primal: &'a IRModule,
    gradient: IRModule,
    grads: BTreeMap<ValueId, ValueId>,
    leaves: BTreeSet<ValueId>,
    types: BTreeMap<ValueId, ValueType>,
}

impl<'a> GradientBuilder<'a> {
    fn new(primal: &'a IRModule) -> Self {
        let mut gradient = IRModule::new();
        gradient.instrs.extend(primal.instrs.clone());
        gradient.next_id = primal.next_id;

        let is_leaf = |i: &&Instr| {
            matches!(
                i,
                Instr::ConstI64(..)
                    | Instr::ConstF64(..)
                    | Instr::ConstTensor(..)
                    | Instr::ConstDenseTensor { .. }
            )
        };
        let leaves = primal.instrs.iter().filter(is_leaf);
        let leaves = leaves.filter_map(ir::instruction_dst).collect();

        Self {
            primal,
            gradient,
            grads: BTreeMap::new(),
            leaves,
            types: shapes::infer(primal),
        }
    }

    /// Refuse when an instruction without a rule lies on the path from an
    /// input to `output`, before any rule asks for the type of its result.
    fn refuse_opaque(&self, output: ValueId) -> Result<(), AutodiffError> {
        let mut on_path = BTreeSet::from([output]);
        for instr in self.primal.instrs.iter().rev() {
            match instruction_dst(instr) {
                None => opaque::refuse_if_on_path(instr, &on_path)?,
                Some(dst) if on_path.contains(&dst) => {
                    on_path.extend(shapes::differentiable_operands(instr));
                }
                Some(_) => {}
            }
        }
        Ok(())
    }

    /// The seed is 1 for each element of the output, so the gradients are those
    /// of the sum of its elements.
    fn seed_output(&mut self, output: ValueId) {
        let seed = match self.types.get(&output).cloned() {
            Some(ty) if ty.literal && ty.dtype == DType::F64 => {
                self.push(|dst| Instr::ConstF64(dst, 1.0))
            }
            Some(ty) if !ty.literal => self.add_const_tensor(ty.dtype, ty.dims, 1.0),
            _ => self.add_const_i64(1),
        };
        self.grads.insert(output, seed);
    }

    fn propagate_gradients(&mut self) -> Result<(), AutodiffError> {
        for instr in self.primal.instrs.iter().rev() {
            let Some(dst) = instruction_dst(instr) else {
                continue;
            };
            let Some(&upstream) = self.grads.get(&dst) else {
                continue;
            };
            // No type: the operands do not fit the instruction, no rule holds.
            self.value_type(dst)?;
            rules::apply_rule(self, instr, upstream)?;
        }
        Ok(())
    }

    fn finish(self) -> GradientResult {
        let mut gradients = BTreeMap::new();
        for id in &self.leaves {
            if let Some(&grad) = self.grads.get(id) {
                gradients.insert(*id, grad);
            }
        }
        GradientResult {
            gradient_module: self.gradient,
            gradients,
        }
    }
}

fn instruction_dst(instr: &Instr) -> Option<ValueId> {
    match instr {
        Instr::ConstI64(dst, ..)
        | Instr::ConstTensor(dst, ..)
        | Instr::BinOp { dst, .. }
        | Instr::Sum { dst, .. }
        | Instr::Mean { dst, .. }
        | Instr::Reshape { dst, .. }
        | Instr::Relu { dst, .. }
        | Instr::ExpandDims { dst, .. }
        | Instr::Squeeze { dst, .. }
        | Instr::Transpose { dst, .. }
        | Instr::Dot { dst, .. }
        | Instr::MatMul { dst, .. }
        | Instr::Conv2d { dst, .. }
        | Instr::Conv2dGradInput { dst, .. }
        | Instr::Conv2dGradFilter { dst, .. }
        | Instr::ReluGrad { dst, .. } => Some(*dst),
        _ => None,
    }
}

impl fmt::Display for GradientResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Gradients:")?;
        for (src, grad) in &self.gradients {
            writeln!(f, "  {:?} -> {:?}", src, grad)?;
        }
        writeln!(f, "\nGradient IR:")?;
        write!(f, "{}", self.gradient_module)
    }
}

// Helper API used by derivative rules.
pub(super) trait GradientOps {
    /// Append the instruction that `make` builds for a new value.
    fn push(&mut self, make: impl FnOnce(ValueId) -> Instr) -> ValueId;
    /// The type of a primal value; an error when it is not known.
    fn value_type(&self, id: ValueId) -> Result<ValueType, AutodiffError>;
    /// Add one part to the gradient of `target`; the part has its shape.
    fn add_grad(&mut self, target: ValueId, contribution: ValueId);

    fn add_const_i64(&mut self, value: i64) -> ValueId {
        self.push(|dst| Instr::ConstI64(dst, value))
    }

    fn add_const_tensor(&mut self, dtype: DType, dims: Vec<ShapeDim>, fill: f64) -> ValueId {
        self.push(|dst| Instr::ConstTensor(dst, dtype, dims, Some(fill)))
    }

    fn add_binop(&mut self, op: BinOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        self.push(|dst| Instr::BinOp { dst, op, lhs, rhs })
    }

    fn add_sum(&mut self, src: ValueId, axes: Vec<i64>) -> ValueId {
        self.push(|dst| Instr::Sum {
            dst,
            src,
            axes,
            keepdims: false,
        })
    }

    fn add_reshape(&mut self, src: ValueId, new_shape: Vec<ShapeDim>) -> ValueId {
        self.push(|dst| Instr::Reshape {
            dst,
            src,
            new_shape,
        })
    }

    fn add_transpose(&mut self, src: ValueId, perm: Vec<i64>) -> ValueId {
        self.push(|dst| Instr::Transpose { dst, src, perm })
    }

    fn add_matmul(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.push(|dst| Instr::MatMul { dst, a, b })
    }
}

impl GradientOps for GradientBuilder<'_> {
    fn push(&mut self, make: impl FnOnce(ValueId) -> Instr) -> ValueId {
        let dst = ValueId(self.gradient.next_id);
        self.gradient.next_id += 1;
        self.gradient.instrs.push(make(dst));
        dst
    }

    fn value_type(&self, id: ValueId) -> Result<ValueType, AutodiffError> {
        self.types
            .get(&id)
            .cloned()
            .ok_or_else(|| AutodiffError::UnsupportedShape {
                reason: format!("the shape of value %{} is not known", id.0),
            })
    }

    fn add_grad(&mut self, target: ValueId, contribution: ValueId) {
        let sum = match self.grads.get(&target).copied() {
            None => contribution,
            Some(existing) => self.add_binop(BinOp::Add, existing, contribution),
        };
        self.grads.insert(target, sum);
    }
}

pub(super) fn as_invalid(msg: impl Into<String>) -> AutodiffError {
    AutodiffError::InvalidInput(msg.into())
}
