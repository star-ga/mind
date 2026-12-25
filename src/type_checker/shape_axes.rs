// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Axis, slice, convolution and squeeze arithmetic on tensor shapes.

use super::{TypeErrSpan, fresh_symbol};
use crate::ast::Span as AstSpan;
use crate::linalg;
use crate::types::{ConvPadding, ShapeDim};
use std::collections::BTreeSet;

pub(super) fn linalg_type_err(op: &str, span: AstSpan, msg: String) -> TypeErrSpan {
    TypeErrSpan {
        msg: format!("`{op}`: {msg}"),
        span,
    }
}

pub(super) fn normalize_axis(
    axis: i32,
    rank: usize,
    span: AstSpan,
    op: &str,
) -> Result<usize, TypeErrSpan> {
    let rank_i32 = rank as i32;
    let idx = if axis < 0 { rank_i32 + axis } else { axis };
    if idx < 0 || idx >= rank_i32 {
        Err(TypeErrSpan {
            msg: format!("axis {axis} out of range for `{op}` (rank {rank})"),
            span,
        })
    } else {
        Ok(idx as usize)
    }
}

pub(super) fn dim_len(dim: &ShapeDim) -> Option<usize> {
    match dim {
        ShapeDim::Known(n) => Some(*n),
        ShapeDim::Sym(_) => None,
    }
}

pub(super) fn slice_len(start: i32, end: i32) -> Option<usize> {
    if start < 0 || end < start {
        None
    } else {
        Some((end - start) as usize)
    }
}

pub(super) fn slice_len_with_step(
    len: Option<usize>,
    start: i32,
    end: i32,
    step: i32,
) -> Option<usize> {
    if step == 0 {
        return None;
    }
    let len = len?;
    let len_i = len as i64;
    let step_i = step as i64;

    let mut start_i = start as i64;
    let mut end_i = end as i64;

    if step_i > 0 {
        if start_i < 0 {
            start_i += len_i;
        }
        if start_i < 0 {
            start_i = 0;
        }
        if start_i > len_i {
            start_i = len_i;
        }

        if end_i < 0 {
            end_i += len_i;
        }
        if end_i < 0 {
            end_i = 0;
        }
        if end_i > len_i {
            end_i = len_i;
        }

        if start_i >= end_i {
            Some(0)
        } else {
            let diff = end_i - start_i;
            Some(((diff + step_i.abs() - 1) / step_i.abs()) as usize)
        }
    } else {
        if len == 0 {
            return Some(0);
        }

        if start_i < 0 {
            start_i += len_i;
        }
        if start_i < -1 {
            start_i = -1;
        }
        if start_i >= len_i {
            start_i = len_i - 1;
        }

        if end_i < 0 {
            end_i += len_i;
        }
        if end_i < -1 {
            end_i = -1;
        }
        if end_i >= len_i {
            end_i = len_i - 1;
        }

        if start_i <= end_i {
            Some(0)
        } else {
            let diff = start_i - end_i;
            Some(((diff + (-step_i) - 1) / (-step_i)) as usize)
        }
    }
}

pub(super) fn conv_channels_compatible(a: &ShapeDim, b: &ShapeDim) -> bool {
    match (a, b) {
        (ShapeDim::Known(x), ShapeDim::Known(y)) => x == y,
        (ShapeDim::Sym(sa), ShapeDim::Sym(sb)) => sa == sb,
        _ => true,
    }
}

pub(super) fn conv_output_dim(
    input: &ShapeDim,
    kernel: Option<&ShapeDim>,
    stride: usize,
    padding: ConvPadding,
    span: AstSpan,
    axis: &str,
) -> Result<ShapeDim, TypeErrSpan> {
    let input_known = dim_len(input);
    let kernel_known = kernel.and_then(dim_len);
    let result = match padding {
        ConvPadding::Valid => linalg::conv_output_dim_valid(input_known, kernel_known, stride),
        ConvPadding::Same => linalg::conv_output_dim_same(input_known, stride),
    };
    match result {
        Ok(Some(v)) => Ok(ShapeDim::Known(v)),
        Ok(None) => Ok(ShapeDim::Sym(fresh_symbol(&format!("_conv_{axis}"), span))),
        Err(msg) => Err(TypeErrSpan {
            msg: format!("`tensor.conv2d`: {msg} ({axis})"),
            span,
        }),
    }
}

fn normalize_axes_list(
    axes: &[i32],
    rank: usize,
    span: AstSpan,
    op: &str,
) -> Result<Vec<usize>, TypeErrSpan> {
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut normalized = Vec::new();
    for &axis in axes {
        let idx = normalize_axis(axis, rank, span, op)?;
        if !seen.insert(idx) {
            return Err(TypeErrSpan {
                msg: format!("duplicate axis {axis} in `{op}`"),
                span,
            });
        }
        normalized.push(idx);
    }
    normalized.sort_unstable();
    Ok(normalized)
}

pub(super) fn normalize_reduce_axes(
    axes: &[i32],
    rank: usize,
    span: AstSpan,
    op: &str,
) -> Result<Vec<usize>, TypeErrSpan> {
    if axes.is_empty() {
        return Ok((0..rank).collect());
    }
    normalize_axes_list(axes, rank, span, op)
}

pub(super) fn reduce_shape(shape: &[ShapeDim], axes: &[usize], keepdims: bool) -> Vec<ShapeDim> {
    if keepdims {
        let mut out = shape.to_vec();
        for &axis in axes {
            if axis < out.len() {
                out[axis] = ShapeDim::Known(1);
            }
        }
        out
    } else {
        let axis_set: BTreeSet<usize> = axes.iter().cloned().collect();
        let mut out = Vec::new();
        for (idx, dim) in shape.iter().enumerate() {
            if !axis_set.contains(&idx) {
                out.push(dim.clone());
            }
        }
        out
    }
}

pub(super) fn known_product(shape: &[ShapeDim]) -> Option<usize> {
    let mut total = 1usize;
    for dim in shape {
        match dim {
            ShapeDim::Known(n) => {
                total = total.checked_mul(*n)?;
            }
            ShapeDim::Sym(_) => return None,
        }
    }
    Some(total)
}

pub(super) fn normalize_expand_axis(
    axis: i32,
    rank: usize,
    span: AstSpan,
) -> Result<usize, TypeErrSpan> {
    let extended = rank + 1;
    let idx = if axis < 0 {
        (extended as i32) + axis
    } else {
        axis
    };
    if idx < 0 || idx > extended as i32 - 1 {
        Err(TypeErrSpan {
            msg: format!("axis {axis} out of range for `tensor.expand_dims` (rank {rank})"),
            span,
        })
    } else {
        Ok(idx as usize)
    }
}

pub(super) fn compute_squeeze_axes(
    shape: &[ShapeDim],
    axes: &[i32],
    span: AstSpan,
) -> Result<Vec<usize>, TypeErrSpan> {
    if axes.is_empty() {
        let mut remove = Vec::new();
        for (idx, dim) in shape.iter().enumerate() {
            if matches!(dim, ShapeDim::Known(1)) {
                remove.push(idx);
            }
        }
        return Ok(remove);
    }
    let normalized = normalize_axes_list(axes, shape.len(), span, "tensor.squeeze")?;
    for &axis in &normalized {
        match shape.get(axis) {
            Some(ShapeDim::Known(1)) => {}
            Some(_) => {
                return Err(TypeErrSpan {
                    msg: format!("cannot squeeze axis {axis}: dimension is not 1"),
                    span,
                });
            }
            None => {
                return Err(TypeErrSpan {
                    msg: format!("axis {axis} out of range for `tensor.squeeze`"),
                    span,
                });
            }
        }
    }
    Ok(normalized)
}
