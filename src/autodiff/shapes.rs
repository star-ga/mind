// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The element type and the extents of each primal value.
//!
//! A gradient has the type of the value that it belongs to. The derivative
//! rules read that type here; a value with no entry has no known type, and a
//! rule that needs it refuses.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::BTreeMap;

use crate::ir::{BinOp, IRModule, Instr, ValueId};
use crate::linalg;
use crate::shapes;
use crate::types::{DType, ShapeDim};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ValueType {
    pub dtype: DType,
    pub dims: Vec<ShapeDim>,
    /// A bare number: it takes the element type of the tensor that it meets.
    pub literal: bool,
}

impl ValueType {
    fn tensor(dtype: &DType, dims: Vec<ShapeDim>) -> Self {
        let dtype = dtype.clone();
        Self {
            dtype,
            dims,
            literal: false,
        }
    }

    fn literal(dtype: DType) -> Self {
        Self {
            dtype,
            dims: Vec::new(),
            literal: true,
        }
    }
}

pub(super) fn infer(module: &IRModule) -> BTreeMap<ValueId, ValueType> {
    let mut known = BTreeMap::new();
    for instr in &module.instrs {
        if let Some((dst, ty)) = infer_one(instr, &known) {
            known.insert(dst, ty);
        }
    }
    known
}

fn infer_one(instr: &Instr, known: &BTreeMap<ValueId, ValueType>) -> Option<(ValueId, ValueType)> {
    let like =
        |src: &ValueId, dims: Vec<ShapeDim>| Some(ValueType::tensor(&known.get(src)?.dtype, dims));
    let dims = |src: &ValueId| Some(known.get(src)?.dims.as_slice());
    let (dst, ty) = match instr {
        Instr::ConstI64(dst, _) => (dst, Some(ValueType::literal(DType::I64))),
        Instr::ConstF64(dst, _) => (dst, Some(ValueType::literal(DType::F64))),
        Instr::ConstTensor(dst, dtype, shape, _)
        | Instr::ConstDenseTensor {
            dst, dtype, shape, ..
        } => (dst, Some(ValueType::tensor(dtype, shape.clone()))),
        Instr::BinOp { dst, lhs, rhs, .. } => (dst, elementwise(known.get(lhs)?, known.get(rhs)?)),
        Instr::Sum {
            dst,
            src,
            axes,
            keepdims,
        }
        | Instr::Mean {
            dst,
            src,
            axes,
            keepdims,
        } => (dst, like(src, reduced(dims(src)?, axes, *keepdims)?)),
        Instr::Relu { dst, src } => (dst, known.get(src).cloned()),
        Instr::Reshape {
            dst,
            src,
            new_shape,
        } => (
            dst,
            like(src, shapes::reshape_shape(dims(src)?, new_shape).ok()?),
        ),
        Instr::ExpandDims { dst, src, axis } => {
            let axis = i32::try_from(*axis).ok()?;
            (
                dst,
                like(src, shapes::expand_dims_shape(dims(src)?, axis).ok()?),
            )
        }
        Instr::Squeeze { dst, src, axes } => (
            dst,
            like(src, shapes::squeeze_shape(dims(src)?, &to_i32(axes)?).ok()?),
        ),
        Instr::Transpose { dst, src, perm } => {
            let src_dims = dims(src)?;
            let perm = permutation(perm, src_dims.len())?;
            (
                dst,
                like(src, shapes::transpose_shape(src_dims, &perm).ok()?),
            )
        }
        Instr::Dot { dst, a, b } | Instr::MatMul { dst, a, b } => {
            let info = linalg::compute_matmul_shape_info(dims(a)?, dims(b)?).ok()?;
            (dst, like(a, info.result_shape))
        }
        Instr::Conv2d {
            dst,
            input,
            filter,
            stride_h,
            stride_w,
            padding,
        } => {
            let (x, w) = (dims(input)?, dims(filter)?);
            let (h, wd) = shapes::conv2d_shape(x, w, *stride_h, *stride_w, *padding).ok()?;
            (dst, like(input, vec![x[0].clone(), h, wd, w[3].clone()]))
        }
        _ => return None,
    };
    Some((*dst, ty?))
}

fn elementwise(l: &ValueType, r: &ValueType) -> Option<ValueType> {
    let dtype = match (l.literal, r.literal) {
        (true, false) => &r.dtype,
        (true, true) if r.dtype == DType::F64 => &r.dtype,
        (false, false) if l.dtype != r.dtype => return None,
        _ => &l.dtype,
    };
    Some(ValueType {
        dtype: dtype.clone(),
        dims: shapes::broadcast_shapes(&l.dims, &r.dims).ok()?,
        literal: l.literal && r.literal,
    })
}

pub(super) fn reduced(src: &[ShapeDim], axes: &[i64], keepdims: bool) -> Option<Vec<ShapeDim>> {
    shapes::reduce_shape(src, &to_i32(axes)?, keepdims).ok()
}

/// The axes of a transpose; an empty list reverses the axes.
pub(super) fn permutation(perm: &[i64], rank: usize) -> Option<Vec<usize>> {
    if perm.is_empty() {
        return Some((0..rank).rev().collect());
    }
    perm.iter().map(|p| usize::try_from(*p).ok()).collect()
}

/// The number of elements that a reduction puts into one result.
pub(super) fn reduced_count(src: &[ShapeDim], axes: &[i64]) -> Option<usize> {
    let axes: Vec<i64> = if axes.is_empty() {
        (0..src.len() as i64).collect()
    } else {
        axes.to_vec()
    };
    axes.iter().try_fold(1usize, |n, axis| {
        match src.get(usize::try_from(*axis).ok()?)? {
            ShapeDim::Known(len) => n.checked_mul(*len),
            ShapeDim::Sym(_) => None,
        }
    })
}

/// The axes over which a value of shape `target` was repeated to get `out`.
pub(super) fn broadcast_axes(out: &[ShapeDim], target: &[ShapeDim]) -> Vec<i64> {
    let lead = out.len() - target.len();
    (0..out.len())
        .filter(|&i| i < lead || out[i] != target[i - lead])
        .map(|i| i as i64)
        .collect()
}

pub(super) fn is_float(dtype: &DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::BF16 | DType::F16)
}

pub(super) fn is_integer(dtype: &DType) -> bool {
    matches!(dtype, DType::I32 | DType::I64)
}

/// The operands through which a gradient flows from `instr` to its inputs.
pub(super) fn differentiable_operands(instr: &Instr) -> Vec<ValueId> {
    match instr {
        Instr::BinOp {
            op: BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne,
            ..
        } => Vec::new(),
        other => {
            let mut operands = Vec::new();
            crate::opt::ir_canonical::for_each_operand(other, |id| operands.push(id));
            operands
        }
    }
}

fn to_i32(axes: &[i64]) -> Option<Vec<i32>> {
    axes.iter().map(|a| i32::try_from(*a).ok()).collect()
}
