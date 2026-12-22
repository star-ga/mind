// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The broadcast rule of two shapes, and the text of a conflict.

use super::ShapeError;
use crate::types::ShapeDim;

pub(super) fn fmt_dim(d: &ShapeDim, sym_prefix: &str) -> String {
    match d {
        ShapeDim::Known(n) => n.to_string(),
        ShapeDim::Sym(s) => format!("{sym_prefix}{s}"),
    }
}

pub(super) fn fmt_shape(shape: &[ShapeDim]) -> String {
    let dims: Vec<String> = shape.iter().map(|d| fmt_dim(d, "")).collect();
    format!("[{}]", dims.join(", "))
}

/// Build the diagnostic for the conflict at index `i` of `lhs`.
fn broadcast_conflict(
    lhs: &[ShapeDim],
    rhs: &[ShapeDim],
    da: &ShapeDim,
    db: &ShapeDim,
    i: isize,
) -> ShapeError {
    // A padded 1 never conflicts, so both shapes have a real axis here; count from the right.
    let axis = -((lhs.len() as isize - i) as i32);
    ShapeError::BroadcastIncompatible {
        lhs: lhs.to_vec(),
        rhs: rhs.to_vec(),
        axis,
        lhs_dim: da.clone(),
        rhs_dim: db.clone(),
    }
}

/// The diagnostic of [`broadcast_shapes`] for two known shapes that conflict.
pub(crate) fn broadcast_conflict_text(lhs: &[usize], rhs: &[usize]) -> String {
    let dims =
        |shape: &[usize]| -> Vec<ShapeDim> { shape.iter().map(|n| ShapeDim::Known(*n)).collect() };
    match broadcast_shapes(&dims(lhs), &dims(rhs)) {
        Err(conflict) => conflict.to_string(),
        Ok(_) => format!("cannot broadcast shapes {lhs:?} and {rhs:?}"),
    }
}

pub fn broadcast_shapes(lhs: &[ShapeDim], rhs: &[ShapeDim]) -> Result<Vec<ShapeDim>, ShapeError> {
    let mut out = Vec::new();
    let mut i = lhs.len() as isize - 1;
    let mut j = rhs.len() as isize - 1;

    while i >= 0 || j >= 0 {
        let da = if i >= 0 {
            lhs[i as usize].clone()
        } else {
            ShapeDim::Known(1)
        };
        let db = if j >= 0 {
            rhs[j as usize].clone()
        } else {
            ShapeDim::Known(1)
        };

        let dim = match (da.clone(), db.clone()) {
            (ShapeDim::Known(x), ShapeDim::Known(y)) => {
                if x == y {
                    ShapeDim::Known(x)
                } else if x == 1 {
                    ShapeDim::Known(y)
                } else if y == 1 {
                    ShapeDim::Known(x)
                } else {
                    return Err(broadcast_conflict(lhs, rhs, &da, &db, i));
                }
            }
            (ShapeDim::Sym(s1), ShapeDim::Sym(s2)) => {
                if s1 == s2 {
                    ShapeDim::Sym(s1)
                } else {
                    return Err(broadcast_conflict(lhs, rhs, &da, &db, i));
                }
            }
            (ShapeDim::Sym(sym), ShapeDim::Known(n)) | (ShapeDim::Known(n), ShapeDim::Sym(sym)) => {
                if n == 1 {
                    ShapeDim::Sym(sym)
                } else {
                    return Err(broadcast_conflict(lhs, rhs, &da, &db, i));
                }
            }
        };

        out.push(dim);
        i -= 1;
        j -= 1;
    }

    out.reverse();
    Ok(out)
}
