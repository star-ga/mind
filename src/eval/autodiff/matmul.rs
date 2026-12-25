// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The backward step of `tensor.dot` and `tensor.matmul`.

use std::collections::HashMap;

use super::{NodeId, Tape, TensorVal, accumulate_grad, reshape_to_target, transpose_tensorval};
use crate::linalg::{self, MatMulShapeInfo};
use crate::types::ShapeDim;

fn expand_grad_for_matmul(grad: &TensorVal, info: &MatMulShapeInfo) -> TensorVal {
    let mut shape = info.broadcast_shape.clone();
    if info.a_was_vec {
        shape.push(ShapeDim::Known(1));
    } else {
        shape.push(info.m_dim.clone());
    }
    if info.b_was_vec {
        shape.push(ShapeDim::Known(1));
    } else {
        shape.push(info.n_dim.clone());
    }
    TensorVal::new(grad.dtype.clone(), shape, grad.fill)
}

fn matmul_preview_simple(lhs: &TensorVal, rhs: &TensorVal) -> Option<(TensorVal, MatMulShapeInfo)> {
    if lhs.dtype != rhs.dtype {
        return None;
    }
    let info = linalg::compute_matmul_shape_info(&lhs.shape, &rhs.shape).ok()?;
    let fill = match (lhs.fill, rhs.fill, linalg::known_dim_value(&info.k_dim)) {
        (Some(a), Some(b), Some(k)) => Some(a * b * k as f64),
        _ => None,
    };
    let result = TensorVal::new(lhs.dtype.clone(), info.result_shape.clone(), fill);
    Some((result, info))
}

fn swap_last_two(rank: usize) -> Vec<usize> {
    let mut axes: Vec<usize> = (0..rank).collect();
    if rank >= 2 {
        axes.swap(rank - 1, rank - 2);
    }
    axes
}

pub(super) fn backprop_matmul_op(
    adj: &mut HashMap<NodeId, TensorVal>,
    tape: &Tape,
    upstream: &TensorVal,
    a: NodeId,
    b: NodeId,
    info: &MatMulShapeInfo,
) {
    let grad_expanded = expand_grad_for_matmul(upstream, info);

    let b_info = &tape.nodes[b.0];
    let b_tensor = TensorVal::new(b_info.dtype.clone(), info.b_shape.clone(), b_info.fill);
    let b_t = transpose_tensorval(&b_tensor, &swap_last_two(info.b_shape.len()));
    if let Some((grad_a, _)) = matmul_preview_simple(&grad_expanded, &b_t) {
        let aligned = reshape_to_target(grad_a, &tape.nodes[a.0].shape);
        accumulate_grad(adj, a, aligned);
    } else {
        let zero = TensorVal::new(
            tape.nodes[a.0].dtype.clone(),
            tape.nodes[a.0].shape.clone(),
            None,
        );
        accumulate_grad(adj, a, zero);
    }

    let a_info = &tape.nodes[a.0];
    let a_tensor = TensorVal::new(a_info.dtype.clone(), info.a_shape.clone(), a_info.fill);
    let a_t = transpose_tensorval(&a_tensor, &swap_last_two(info.a_shape.len()));
    if let Some((grad_b, _)) = matmul_preview_simple(&a_t, &grad_expanded) {
        let aligned = reshape_to_target(grad_b, &tape.nodes[b.0].shape);
        accumulate_grad(adj, b, aligned);
    } else {
        let zero = TensorVal::new(
            tape.nodes[b.0].dtype.clone(),
            tape.nodes[b.0].shape.clone(),
            None,
        );
        accumulate_grad(adj, b, zero);
    }
}
