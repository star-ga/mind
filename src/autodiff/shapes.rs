// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The element type and the extents of each primal value.
//!
//! A gradient has the type of the value that it belongs to. The derivative
//! rules read that type here. A value with no known type has the reason, and a
//! rule that needs the type refuses with it.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::BTreeMap;

use crate::ir::{self, BinOp, IRModule, IndexSpec, Instr, SliceSpec, ValueId};
use crate::linalg;
use crate::opt::ir_canonical::for_each_operand;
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

/// The type of each value, or the reason why it is not known.
pub(super) type Types = BTreeMap<ValueId, Result<ValueType, String>>;

pub(super) fn infer(module: &IRModule) -> Types {
    let mut known = Types::new();
    for instr in &module.instrs {
        if let Some(dst) = ir::instruction_dst(instr) {
            let ty = infer_one(instr, &known);
            known.insert(dst, ty);
        }
    }
    known
}

fn text(error: impl std::fmt::Display) -> String {
    error.to_string()
}

fn infer_one(instr: &Instr, known: &Types) -> Result<ValueType, String> {
    let of = |id: &ValueId| match known.get(id) {
        Some(ty) => ty.as_ref().map_err(String::clone),
        None => Err(format!("value %{} has no definition with a type", id.0)),
    };
    let dims = |src: &ValueId| Ok::<_, String>(of(src)?.dims.as_slice());
    let shape = match instr {
        Instr::ConstI64(..) => return Ok(ValueType::literal(DType::I64)),
        Instr::ConstF64(..) => return Ok(ValueType::literal(DType::F64)),
        Instr::ConstTensor(_, dtype, shape, _) | Instr::ConstDenseTensor { dtype, shape, .. } => {
            return Ok(ValueType::tensor(dtype, shape.clone()));
        }
        Instr::BinOp { lhs, rhs, .. } => return elementwise(of(lhs)?, of(rhs)?),
        Instr::Relu { src, .. } => return of(src).cloned(),
        Instr::Sum {
            src,
            axes,
            keepdims,
            ..
        }
        | Instr::Mean {
            src,
            axes,
            keepdims,
            ..
        } => reduced(dims(src)?, axes, *keepdims)?,
        Instr::Reshape { src, new_shape, .. } => {
            shapes::reshape_shape(dims(src)?, new_shape).map_err(text)?
        }
        Instr::ExpandDims { src, axis, .. } => {
            let axis = i32::try_from(*axis).map_err(text)?;
            shapes::expand_dims_shape(dims(src)?, axis).map_err(text)?
        }
        Instr::Squeeze { src, axes, .. } => {
            shapes::squeeze_shape(dims(src)?, &to_i32(axes)?).map_err(text)?
        }
        Instr::Transpose { src, perm, .. } => {
            let src = dims(src)?;
            shapes::transpose_shape(src, &permutation(perm, src.len())?).map_err(text)?
        }
        Instr::Dot { a, b, .. } | Instr::MatMul { a, b, .. } => {
            linalg::compute_matmul_shape_info(dims(a)?, dims(b)?)?.result_shape
        }
        Instr::Conv2d {
            input,
            filter,
            stride_h,
            stride_w,
            padding,
            ..
        } => {
            let (x, w) = (dims(input)?, dims(filter)?);
            let (h, wd) =
                shapes::conv2d_shape(x, w, *stride_h, *stride_w, *padding).map_err(text)?;
            vec![x[0].clone(), h, wd, w[3].clone()]
        }
        Instr::Slice {
            src, dims: taken, ..
        } => {
            let src = dims(src)?;
            reads_all(taken, src).then(|| src.to_vec()).ok_or(PART)?
        }
        Instr::Index { src, indices, .. } => only_position(indices, dims(src)?).ok_or(PART)?,
        _ => return Err("no type rule for the instruction that defines it".to_string()),
    };
    // Each instruction above has the element type of its first operand.
    let mut first = None;
    for_each_operand(instr, |id| first = first.or(Some(id)));
    let first = first.ok_or("an instruction with no operand")?;
    Ok(ValueType::tensor(&of(&first)?.dtype, shape))
}

fn elementwise(l: &ValueType, r: &ValueType) -> Result<ValueType, String> {
    let dtype = match (l.literal, r.literal) {
        (true, false) => &r.dtype,
        (true, true) if r.dtype == DType::F64 => &r.dtype,
        (false, false) if l.dtype != r.dtype => {
            let (l, r) = (&l.dtype, &r.dtype);
            return Err(format!(
                "the operands have the element types {l:?} and {r:?}"
            ));
        }
        _ => &l.dtype,
    };
    Ok(ValueType {
        dtype: dtype.clone(),
        dims: shapes::broadcast_shapes(&l.dims, &r.dims).map_err(text)?,
        literal: l.literal && r.literal,
    })
}

/// An index or a slice has a type, and so a gradient, only where it reads every element.
const PART: &str = "it is not known to read every element of its source";

/// Whether a slice reads every element of `dims`: each axis that it names from 0
/// to its length, with step 1. The lowering keeps axis, start and step as the
/// program writes them, so a part cannot look like the whole.
fn reads_all(taken: &[SliceSpec], dims: &[ShapeDim]) -> bool {
    taken.iter().all(|spec| {
        let len = axis_of(spec.axis, dims.len()).map(|axis| &dims[axis]);
        len.is_some_and(|len| {
            let to_end = |end| matches!(len, ShapeDim::Known(n) if i64::try_from(*n) == Ok(end));
            spec.start == 0 && spec.stride == 1 && spec.end.is_none_or(to_end)
        })
    })
}

/// The shape that is left after an index into an axis of the length 1.
fn only_position(indices: &[IndexSpec], dims: &[ShapeDim]) -> Option<Vec<ShapeDim>> {
    let [spec] = indices else { return None };
    let axis = axis_of(spec.axis, dims.len())?;
    let mut rest = dims.to_vec();
    (rest.remove(axis) == ShapeDim::Known(1) && spec.index == 0).then_some(rest)
}

/// An axis of the IR; a negative one counts from the end.
fn axis_of(axis: i64, rank: usize) -> Option<usize> {
    linalg::normalize_axis(i32::try_from(axis).ok()?, rank).ok()
}

pub(super) fn reduced(
    src: &[ShapeDim],
    axes: &[i64],
    keepdims: bool,
) -> Result<Vec<ShapeDim>, String> {
    shapes::reduce_shape(src, &to_i32(axes)?, keepdims).map_err(text)
}

/// The axes of a transpose; an empty list reverses the axes, and a negative one
/// counts from the end.
pub(super) fn permutation(perm: &[i64], rank: usize) -> Result<Vec<usize>, String> {
    if perm.is_empty() {
        return Ok((0..rank).rev().collect());
    }
    linalg::normalize_permutation(&to_i32(perm)?, rank)
}

/// The number of elements that a reduction puts into one result. A negative axis
/// counts from the end.
pub(super) fn reduced_count(src: &[ShapeDim], axes: &[i64]) -> Option<usize> {
    let axes: Vec<i64> = if axes.is_empty() {
        (0..src.len() as i64).collect()
    } else {
        axes.to_vec()
    };
    let from_start = |axis: &i64| axis + if *axis < 0 { src.len() as i64 } else { 0 };
    axes.iter().try_fold(1usize, |n, axis| {
        match src.get(usize::try_from(from_start(axis)).ok()?)? {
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
            for_each_operand(other, |id| operands.push(id));
            operands
        }
    }
}

fn to_i32(axes: &[i64]) -> Result<Vec<i32>, String> {
    let axes = axes.iter().map(|a| i32::try_from(*a).map_err(text));
    axes.collect()
}
