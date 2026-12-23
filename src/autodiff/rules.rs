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

use crate::ir::{BinOp, Instr, ValueId};
use crate::types::ShapeDim;

use super::engine::GradientOps;
use super::engine::as_invalid;
use super::error::AutodiffError;
use super::shapes::{self, ValueType};

/// Add to `target` its part of a gradient that has the shape `out`: summed over
/// the axes over which the operation repeated `target`.
fn add_reduced(
    ops: &mut impl GradientOps,
    target: ValueId,
    contribution: ValueId,
    out: &[ShapeDim],
) -> Result<(), AutodiffError> {
    let dims = ops.value_type(target)?.dims;
    let axes = shapes::broadcast_axes(out, &dims);
    let mut grad = contribution;
    if !axes.is_empty() {
        let left = out.len() - axes.len();
        grad = ops.add_sum(grad, axes);
        if left != dims.len() {
            grad = ops.add_reshape(grad, dims);
        }
    }
    ops.add_grad(target, grad);
    Ok(())
}

/// The gradient of a reduction: each source element gets `scale * upstream`.
fn add_spread(
    ops: &mut impl GradientOps,
    (dst, src): (ValueId, ValueId),
    (axes, scale): (&[i64], f64),
    upstream: ValueId,
) -> Result<(), AutodiffError> {
    let ValueType { dtype, dims, .. } = ops.value_type(src)?;
    let out = ops.value_type(dst)?.dims;
    if dims.is_empty() {
        ops.add_grad(src, upstream);
        return Ok(());
    }
    let kept = shapes::reduced(&dims, axes, true)
        .ok_or_else(|| as_invalid("invalid reduction axes for autodiff"))?;
    let mut spread = upstream;
    if !out.is_empty() && out != kept {
        spread = ops.add_reshape(spread, kept);
    }
    let fill = ops.add_const_tensor(dtype, dims, scale);
    let grad = ops.add_binop(BinOp::Mul, spread, fill);
    ops.add_grad(src, grad);
    Ok(())
}

/// The four extents of a convolution operand; each must be a number.
fn known4(
    ops: &impl GradientOps,
    id: ValueId,
    name: &str,
    layout: &str,
) -> Result<[usize; 4], AutodiffError> {
    let dims = ops.value_type(id).map(|ty| ty.dims).unwrap_or_default();
    match dims.as_slice() {
        [
            ShapeDim::Known(a),
            ShapeDim::Known(b),
            ShapeDim::Known(c),
            ShapeDim::Known(d),
        ] => Ok([*a, *b, *c, *d]),
        _ => Err(AutodiffError::UnsupportedShape {
            reason: format!("{name} shape is not statically known ({layout})"),
        }),
    }
}

pub(super) fn apply_rule(
    ops: &mut impl GradientOps,
    instr: &Instr,
    upstream: ValueId,
) -> Result<(), AutodiffError> {
    match instr {
        // Constant leaves: no input to propagate a gradient into.
        Instr::ConstI64(..) | Instr::ConstF64(..) | Instr::ConstTensor(..) => Ok(()),
        Instr::BinOp { dst, op, lhs, rhs } => {
            match op {
                BinOp::Add => {
                    let out = ops.value_type(*dst)?.dims;
                    add_reduced(ops, *lhs, upstream, &out)?;
                    add_reduced(ops, *rhs, upstream, &out)?;
                }
                BinOp::Sub => {
                    let out = ops.value_type(*dst)?.dims;
                    add_reduced(ops, *lhs, upstream, &out)?;
                    let neg_one = ops.add_const_i64(-1);
                    let rhs_contrib = ops.add_binop(BinOp::Mul, upstream, neg_one);
                    add_reduced(ops, *rhs, rhs_contrib, &out)?;
                }
                BinOp::Mul => {
                    let out = ops.value_type(*dst)?.dims;
                    let dlhs = ops.add_binop(BinOp::Mul, upstream, *rhs);
                    let drhs = ops.add_binop(BinOp::Mul, upstream, *lhs);
                    add_reduced(ops, *lhs, dlhs, &out)?;
                    add_reduced(ops, *rhs, drhs, &out)?;
                }
                BinOp::Div => {
                    // c = a / b.  dc/da = 1/b      -> da = upstream / b.
                    //             dc/db = -a / b^2  -> db = -(upstream / b) * c.
                    // Written with the quotient c, not with b * b, which leaves
                    // the range of the element type long before a / b^2 does.
                    let ValueType { dtype, dims, .. } = ops.value_type(*dst)?;
                    if shapes::is_integer(&dtype) {
                        return Err(AutodiffError::UnsupportedOp {
                            op: "integer division (its result is truncated)",
                        });
                    }
                    let dlhs = ops.add_binop(BinOp::Div, upstream, *rhs);
                    let scaled = ops.add_binop(BinOp::Mul, dlhs, *dst);
                    let neg_one = ops.add_const_i64(-1);
                    let drhs = ops.add_binop(BinOp::Mul, scaled, neg_one);
                    add_reduced(ops, *lhs, dlhs, &dims)?;
                    add_reduced(ops, *rhs, drhs, &dims)?;
                }
                BinOp::Mod => {
                    return Err(AutodiffError::UnsupportedOp { op: "mod" });
                }
                // Comparison ops are non-differentiable (gradient is zero)
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    // No gradient contribution from comparison operations
                }
                // Bitwise / shift ops are integer bit-manipulation, not
                // differentiable. Fail loudly (like Div/Mod) rather than emit a
                // silent zero gradient — a bitwise op in an autodiff graph is
                // almost certainly an error, and a silent zero would mask it
                // (the silent-wrong-training trap). These BinOp variants are
                // `std-surface`-gated, so the arm carries the same cfg — without
                // it the variants don't exist and the match is already complete.
                #[cfg(feature = "std-surface")]
                BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => {
                    return Err(AutodiffError::UnsupportedOp {
                        op: "bitwise/shift",
                    });
                }
            }
            Ok(())
        }
        // `dot` of two vectors is a number times each vector; every other `dot`
        // has the shape rule of `matmul`.
        Instr::Dot { a, b, .. }
            if ops.value_type(*a)?.dims.len() == 1 && ops.value_type(*b)?.dims.len() == 1 =>
        {
            let da = ops.add_binop(BinOp::Mul, upstream, *b);
            let db = ops.add_binop(BinOp::Mul, upstream, *a);
            ops.add_grad(*a, da);
            ops.add_grad(*b, db);
            Ok(())
        }
        Instr::MatMul { a, b, .. } | Instr::Dot { a, b, .. } => {
            if ops.value_type(*a)?.dims.len() != 2 || ops.value_type(*b)?.dims.len() != 2 {
                return Err(AutodiffError::UnsupportedShape {
                    reason: "matmul has a gradient for two matrices of rank 2 only".to_string(),
                });
            }
            let bt = ops.add_transpose(*b, vec![1, 0]);
            let at = ops.add_transpose(*a, vec![1, 0]);
            let da = ops.add_matmul(upstream, bt);
            let db = ops.add_matmul(at, upstream);
            ops.add_grad(*a, da);
            ops.add_grad(*b, db);
            Ok(())
        }
        Instr::Conv2d {
            input,
            filter,
            stride_h,
            stride_w,
            padding,
            ..
        } => {
            // Conv2d backward reuses the existing Conv2dGradInput / Conv2dGradFilter
            // ops. Both need a static 4-D shape (input NHWC / filter HWIO) to size
            // their output; if the shape is dynamic we fail loud rather than emit a
            // conv backward against a guessed shape (silent-wrong training).
            let input_shape = known4(ops, *input, "conv2d input", "NHWC")?;
            let filter_shape = known4(ops, *filter, "conv2d filter", "HWIO")?;
            let (stride_h, stride_w, padding) = (*stride_h, *stride_w, *padding);
            let dinput = ops.push(|dst| Instr::Conv2dGradInput {
                dst,
                dy: upstream,
                filter: *filter,
                input_shape,
                stride_h,
                stride_w,
                padding,
            });
            ops.add_grad(*input, dinput);
            let dfilter = ops.push(|dst| Instr::Conv2dGradFilter {
                dst,
                input: *input,
                dy: upstream,
                filter_shape,
                stride_h,
                stride_w,
                padding,
            });
            ops.add_grad(*filter, dfilter);
            Ok(())
        }
        Instr::Conv2dGradInput { .. } => Err(AutodiffError::UnsupportedOp {
            op: "conv2d_grad_input",
        }),
        Instr::Conv2dGradFilter { .. } => Err(AutodiffError::UnsupportedOp {
            op: "conv2d_grad_filter",
        }),
        // ReLU backward: dx = grad * step(src), emitted as a dedicated
        // `ReluGrad` op so the masking is a single deterministic elementwise
        // map (cmpf + select) rather than a float comparison routed through an
        // integer-only `cmpi`. `upstream` is the incoming gradient; `src` is the
        // original ReLU input. The step gate is non-differentiable, so no
        // gradient flows back into the mask — only into `src`.
        Instr::Relu { src, .. } => {
            let dsrc = ops.push(|dst| Instr::ReluGrad {
                dst,
                grad: upstream,
                src: *src,
            });
            ops.add_grad(*src, dsrc);
            Ok(())
        }
        Instr::Transpose { src, perm, .. } => {
            let rank = ops.value_type(*src)?.dims.len();
            let perm = shapes::permutation(perm, rank)
                .ok_or_else(|| as_invalid("invalid transpose permutation"))?;
            let mut inverse = vec![0; rank];
            for (idx, &p) in perm.iter().enumerate() {
                let slot = inverse
                    .get_mut(p)
                    .ok_or_else(|| as_invalid("invalid transpose permutation"))?;
                *slot = idx as i64;
            }
            let back = ops.add_transpose(upstream, inverse);
            ops.add_grad(*src, back);
            Ok(())
        }
        Instr::Sum { dst, src, axes, .. } => add_spread(ops, (*dst, *src), (axes, 1.0), upstream),
        // Each of the `count` averaged elements gets 1/count of the gradient.
        Instr::Mean { dst, src, axes, .. } => {
            let ValueType { dtype, dims, .. } = ops.value_type(*src)?;
            if !shapes::is_float(&dtype) {
                return Err(AutodiffError::UnsupportedOp {
                    op: "mean over elements that are not floating point",
                });
            }
            let count = shapes::reduced_count(&dims, axes)
                .filter(|n| *n > 0)
                .ok_or_else(|| AutodiffError::UnsupportedShape {
                    reason: "the number of elements that the mean averages is not statically known, or it is 0".to_string(),
                })?;
            add_spread(ops, (*dst, *src), (axes, 1.0 / count as f64), upstream)
        }
        Instr::Reshape { src, .. } | Instr::ExpandDims { src, .. } | Instr::Squeeze { src, .. } => {
            let dims = ops.value_type(*src)?.dims;
            let back = ops.add_reshape(upstream, dims);
            ops.add_grad(*src, back);
            Ok(())
        }
        Instr::Output(_) => Ok(()),
        // No autodiff rule for this instruction. Fail loud rather than return a
        // silent zero gradient — the wedge forbids silently-wrong training.
        // Differentiation covers the Core-v1 tensor ops (see docs/autodiff.md);
        // function/control-flow/std-surface ops are intentionally not handled.
        _ => Err(as_invalid(
            "no autodiff rule for this IR instruction; differentiation supports the \
             Core-v1 tensor ops only (function, control-flow, and std-surface ops are \
             not differentiable — see docs/autodiff.md)",
        )),
    }
}
