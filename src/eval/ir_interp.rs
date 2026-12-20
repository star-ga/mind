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

use std::collections::HashMap;

use crate::eval::EvalError;
use crate::eval::int_div;
use crate::eval::value::TensorVal;
use crate::eval::value::Value;
use crate::ir::BinOp;
use crate::ir::IRModule;
use crate::ir::Instr;
use crate::ir::ValueId;
use crate::types::ShapeDim;

#[path = "ir_interp_tensor.rs"]
mod tensor_ops;
use tensor_ops::{tensor_scalar, tensor_tensor};

/// Evaluate the straight-line preview of `ir`. A division that traps under the
/// integer division rule (`x / 0`, `x % 0`, `INT_MIN / -1`, `INT_MIN % -1`;
/// docs/errors.md "Integer division trap") ends the evaluation with the typed
/// trap, the in-process form of the exit status 79 of a compiled build.
pub fn eval_ir(ir: &IRModule) -> Result<Value, EvalError> {
    let mut vals: HashMap<ValueId, Value> = HashMap::new();
    let mut last = Value::Int(0);

    for instr in &ir.instrs {
        match instr {
            Instr::ConstI64(id, n) => {
                vals.insert(*id, Value::Int(*n));
            }
            Instr::ConstTensor(id, dtype, shape, fill) => {
                vals.insert(
                    *id,
                    Value::Tensor(TensorVal::new(dtype.clone(), shape.clone(), *fill)),
                );
            }
            Instr::BinOp { dst, op, lhs, rhs } => {
                let l = vals.get(lhs).cloned().unwrap_or(Value::Int(0));
                let r = vals.get(rhs).cloned().unwrap_or(Value::Int(0));
                let v = eval_binop(*op, l, r)?;
                vals.insert(*dst, v.clone());
                last = v;
            }
            Instr::Sum { dst, src, .. } => {
                let input = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let out = match input {
                    Value::Tensor(t) => Value::Tensor(TensorVal::new(t.dtype, vec![], t.fill)),
                    other => other,
                };
                vals.insert(*dst, out.clone());
                last = out;
            }
            Instr::Mean { dst, src, .. } => {
                let input = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let out = match input {
                    Value::Tensor(t) => Value::Tensor(TensorVal::new(t.dtype, vec![], t.fill)),
                    other => other,
                };
                vals.insert(*dst, out.clone());
                last = out;
            }
            Instr::Relu { dst, src } => {
                let input = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let out = match input {
                    // ReLU preserves shape; the constant-fill preview clamps at 0.
                    Value::Tensor(t) => {
                        Value::Tensor(TensorVal::new(t.dtype, t.shape, t.fill.map(|f| f.max(0.0))))
                    }
                    other => other,
                };
                vals.insert(*dst, out.clone());
                last = out;
            }
            Instr::ReluGrad { dst, grad, src } => {
                // Backward ReLU preview: dx = grad * step(src). Shape-preserving
                // (dx matches grad/src). On the constant-fill model the gate is
                // src.fill > 0; otherwise the gradient is zeroed.
                let grad_val = vals.get(grad).cloned().unwrap_or(Value::Int(0));
                let src_val = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let out = match (grad_val, src_val) {
                    (Value::Tensor(g), Value::Tensor(s)) => {
                        let gated = match (g.fill, s.fill) {
                            (Some(gf), Some(sf)) => Some(if sf > 0.0 { gf } else { 0.0 }),
                            _ => None,
                        };
                        Value::Tensor(TensorVal::new(g.dtype, g.shape, gated))
                    }
                    (other, _) => other,
                };
                vals.insert(*dst, out.clone());
                last = out;
            }
            Instr::Reshape {
                dst,
                src,
                new_shape,
            } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let reshaped = match value {
                    Value::Tensor(t) => {
                        Value::Tensor(TensorVal::new(t.dtype, new_shape.clone(), t.fill))
                    }
                    other => other,
                };
                vals.insert(*dst, reshaped.clone());
                last = reshaped;
            }
            Instr::ExpandDims { dst, src, axis } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let expanded = match value {
                    Value::Tensor(t) => {
                        let mut shape = t.shape.clone();
                        let axis = (*axis).clamp(0, shape.len() as i64) as usize;
                        shape.insert(axis, ShapeDim::Known(1));
                        Value::Tensor(TensorVal::new(t.dtype, shape, t.fill))
                    }
                    other => other,
                };
                vals.insert(*dst, expanded.clone());
                last = expanded;
            }
            Instr::Squeeze { dst, src, axes } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                let squeezed = match value {
                    Value::Tensor(t) => {
                        let mut shape = Vec::new();
                        for (i, dim) in t.shape.iter().enumerate() {
                            if axes.iter().any(|axis| *axis as usize == i) {
                                continue;
                            }
                            shape.push(dim.clone());
                        }
                        Value::Tensor(TensorVal::new(t.dtype, shape, t.fill))
                    }
                    other => other,
                };
                vals.insert(*dst, squeezed.clone());
                last = squeezed;
            }
            Instr::Transpose { dst, src, .. } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                vals.insert(*dst, value.clone());
                last = value;
            }
            Instr::Dot { dst, a, b } => {
                let lhs = vals.get(a).cloned().unwrap_or(Value::Int(0));
                let rhs = vals.get(b).cloned().unwrap_or(Value::Int(0));
                let v = match (lhs, rhs) {
                    (Value::Tensor(at), Value::Tensor(bt)) => {
                        let fill = match (at.fill, bt.fill) {
                            (Some(x), Some(y)) => Some(x * y),
                            _ => None,
                        };
                        Value::Tensor(TensorVal::new(at.dtype, vec![], fill))
                    }
                    _ => Value::Int(0),
                };
                vals.insert(*dst, v.clone());
                last = v;
            }
            Instr::MatMul { dst, a, b } => {
                let lhs = vals.get(a).cloned().unwrap_or(Value::Int(0));
                let rhs = vals.get(b).cloned().unwrap_or(Value::Int(0));
                let v = match (lhs, rhs) {
                    (Value::Tensor(at), Value::Tensor(bt)) => {
                        let shape = broadcast_matmul_shape(&at.shape, &bt.shape);
                        let fill = match (at.fill, bt.fill) {
                            (Some(x), Some(y)) => Some(x * y),
                            _ => None,
                        };
                        Value::Tensor(TensorVal::new(at.dtype, shape, fill))
                    }
                    _ => Value::Int(0),
                };
                vals.insert(*dst, v.clone());
                last = v;
            }
            Instr::Conv2d { dst, input, .. } => {
                let value = vals.get(input).cloned().unwrap_or(Value::Int(0));
                vals.insert(*dst, value.clone());
                last = value;
            }
            Instr::Conv2dGradInput {
                dst, input_shape, ..
            } => {
                // Create a tensor with the input shape
                let shape: Vec<ShapeDim> =
                    input_shape.iter().map(|d| ShapeDim::Known(*d)).collect();
                let v = Value::Tensor(TensorVal::new(crate::types::DType::F32, shape, None));
                vals.insert(*dst, v.clone());
                last = v;
            }
            Instr::Conv2dGradFilter {
                dst, filter_shape, ..
            } => {
                // Create a tensor with the filter shape
                let shape: Vec<ShapeDim> =
                    filter_shape.iter().map(|d| ShapeDim::Known(*d)).collect();
                let v = Value::Tensor(TensorVal::new(crate::types::DType::F32, shape, None));
                vals.insert(*dst, v.clone());
                last = v;
            }
            Instr::Index { dst, src, .. } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                vals.insert(*dst, value.clone());
                last = value;
            }
            Instr::Slice { dst, src, .. } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                vals.insert(*dst, value.clone());
                last = value;
            }
            Instr::Gather { dst, src, .. } => {
                let value = vals.get(src).cloned().unwrap_or(Value::Int(0));
                vals.insert(*dst, value.clone());
                last = value;
            }
            Instr::Output(id) => {
                if let Some(v) = vals.get(id).cloned() {
                    last = v;
                }
            }
            // The variants below are NOT modelled by this preview evaluator.
            // They are listed explicitly rather than swallowed by a `_ => {}`
            // wildcard so that adding an `Instr` variant fails to COMPILE here
            // instead of being silently ignored at runtime — a wildcard is what
            // let a control-flow program report the last *handled* value
            // (`Int(0)`) as if it were the program's result. The conformance
            // suite no longer uses this function as its runtime-value oracle
            // (see `conformance::run_value_oracle`); it remains the cheap
            // constant-fill preview printed by `mindc <file>`.
            Instr::ConstF64(..)
            | Instr::ConstDenseTensor { .. }
            | Instr::SparseAttr { .. }
            | Instr::FnDef { .. }
            | Instr::Call { .. }
            | Instr::Return { .. }
            | Instr::Param { .. } => {}
            #[cfg(feature = "std-surface")]
            Instr::ConstArray { .. }
            | Instr::ArrayLoad { .. }
            | Instr::ArrayStore { .. }
            | Instr::While { .. }
            | Instr::Break { .. }
            | Instr::Continue { .. }
            | Instr::If { .. }
            | Instr::VecLoad { .. }
            | Instr::VecLoadI32 { .. }
            | Instr::VecStore { .. }
            | Instr::VecFma { .. }
            | Instr::VecMulAddQ16 { .. }
            | Instr::VecReduceAdd { .. }
            | Instr::VecReduceAddI64 { .. }
            | Instr::Region { .. }
            | Instr::ExternFnDecl { .. }
            // STRLIT-RODATA: the preview keeps no memory model (calls and stores are
            // not run either), so a literal handle is not evaluated here.
            // KL-INTERP-LITWRITE (docs/ir-stability.md): a store into a literal is not
            // modelled; pinned by `kl_interp_litwrite_store_into_literal_is_not_modelled`.
            | Instr::ConstStr { .. } => {}
        }
    }

    Ok(last)
}

fn eval_binop(op: BinOp, left: Value, right: Value) -> Result<Value, EvalError> {
    match (left, right) {
        (Value::Int(a), Value::Int(b)) => Ok(Value::Int(match op {
            BinOp::Add => a + b,
            BinOp::Sub => a - b,
            BinOp::Mul => a * b,
            BinOp::Div => int_div::div(a, b)?,
            BinOp::Mod => int_div::rem(a, b)?,
            BinOp::Lt => (a < b) as i64,
            BinOp::Le => (a <= b) as i64,
            BinOp::Gt => (a > b) as i64,
            BinOp::Ge => (a >= b) as i64,
            BinOp::Eq => (a == b) as i64,
            BinOp::Ne => (a != b) as i64,
            // Phase 6.5 Stage 1a — bitwise ops interpreted on i64.
            #[cfg(feature = "std-surface")]
            BinOp::BitAnd => a & b,
            #[cfg(feature = "std-surface")]
            BinOp::BitOr => a | b,
            #[cfg(feature = "std-surface")]
            BinOp::BitXor => a ^ b,
            #[cfg(feature = "std-surface")]
            BinOp::Shl => a.wrapping_shl(b as u32),
            #[cfg(feature = "std-surface")]
            BinOp::Shr => a >> b,
        })),
        (Value::Tensor(t), Value::Int(s)) => Ok(tensor_scalar(op, t, s as f64, true)),
        (Value::Int(s), Value::Tensor(t)) => Ok(tensor_scalar(op, t, s as f64, false)),
        (Value::Tensor(a), Value::Tensor(b)) => Ok(tensor_tensor(op, a, b)),
        (other, _) => Ok(other),
    }
}

fn broadcast_matmul_shape(a: &[ShapeDim], b: &[ShapeDim]) -> Vec<ShapeDim> {
    let mut out = Vec::new();
    out.extend_from_slice(a);
    out.extend_from_slice(b);
    out
}

#[cfg(all(test, feature = "std-surface"))]
mod tests {
    use super::*;

    /// Pins the named limit KL-INTERP-LITWRITE (docs/ir-stability.md): this
    /// preview keeps no memory model, so a store into a String literal is NOT
    /// modelled (it is neither refused nor applied). The result of a module that
    /// "writes" into a literal equals the result of the same module without the
    /// literal and the store. When the interpreter gains a memory model, this test
    /// must turn into a refusal test (`lit_write_refused_interp`).
    #[test]
    fn kl_interp_litwrite_store_into_literal_is_not_modelled() {
        let mut plain = IRModule::new();
        plain.instrs.push(Instr::ConstI64(ValueId(0), 40));
        plain.instrs.push(Instr::ConstI64(ValueId(1), 2));
        plain.instrs.push(Instr::BinOp {
            dst: ValueId(2),
            op: BinOp::Add,
            lhs: ValueId(0),
            rhs: ValueId(1),
        });
        let mut with_lit = IRModule::new();
        with_lit.instrs.push(Instr::ConstStr {
            dst: ValueId(10),
            value: "lit".to_string(),
        });
        with_lit.instrs.push(Instr::ConstI64(ValueId(11), 65));
        with_lit.instrs.push(Instr::Call {
            dst: ValueId(12),
            name: "__mind_store_i8".to_string(),
            args: vec![ValueId(10), ValueId(11)],
            resolved_callee: None,
        });
        with_lit.instrs.extend(plain.instrs.iter().cloned());
        assert!(with_lit.instrs.len() == plain.instrs.len() + 3);
        match (eval_ir(&plain), eval_ir(&with_lit)) {
            (Ok(Value::Int(a)), Ok(Value::Int(b))) => {
                assert_eq!(a, 42, "control: the plain module evaluates to 42");
                assert_eq!(a, b, "a store into a literal must not change the result");
            }
            other => panic!("expected two Int results, got {other:?}"),
        }
    }
}
