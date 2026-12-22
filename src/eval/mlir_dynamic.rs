// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The size operands of a tensor with symbolic dimensions in emitted MLIR (issue #419).
//!
//! `tensor.empty() : tensor<?x4xf32>` is no MLIR: each `?` needs an operand. The size of a
//! symbolic dimension is `tensor.dim` of the operand that has it. A static shape needs no line,
//! so its text does not move.

use std::fmt::Write;

use crate::ir::ValueId;
use crate::types::ShapeDim;

/// The `iterator_types` and the identity map of an elementwise op of `rank` dimensions.
pub(crate) fn parallel(rank: usize) -> (String, String) {
    let dims: Vec<String> = (0..rank).map(|d| format!("d{d}")).collect();
    let dims = dims.join(", ");
    let iters = vec!["\"parallel\""; rank].join(", ");
    (iters, format!("affine_map<({dims}) -> ({dims})>"))
}

/// `(operand, its MLIR type, axis)`: that dimension of the operand has the wanted size.
pub(crate) struct SizeOf<'a>(pub ValueId, pub &'a str, pub usize);

/// Write `name = tensor.dim source`, an `index`.
pub(crate) fn dim(body: &mut String, name: &str, of: &SizeOf) {
    let SizeOf(ValueId(value), ty, axis) = of;
    writeln!(body, "    {name}_axis = arith.constant {axis} : index")
        .and_then(|()| writeln!(body, "    {name} = tensor.dim %{value}, {name}_axis : {ty}"))
        .expect("write to string cannot fail");
}

/// The size of each dimension of `shape` as an operand of `tensor.extract_slice`: the number of a
/// known one, the `tensor.dim` (named after `name`) of a symbolic one.
pub(crate) fn sizes<'a>(
    body: &mut String,
    name: &str,
    shape: &[ShapeDim],
    of: impl Fn(usize) -> SizeOf<'a>,
) -> Vec<String> {
    let mut size = |(axis, extent): (usize, &ShapeDim)| match extent {
        ShapeDim::Known(n) => n.to_string(),
        ShapeDim::Sym(_) => {
            let size = format!("{name}_d{axis}");
            dim(body, &size, &of(axis));
            size
        }
    };
    shape.iter().enumerate().map(&mut size).collect()
}

/// Write `name = tensor.empty(..) : ty`, the uninitialised tensor of `shape`.
pub(crate) fn empty<'a>(
    body: &mut String,
    name: &str,
    shape: &[ShapeDim],
    ty: &str,
    of: impl Fn(usize) -> SizeOf<'a>,
) {
    let mut operands = sizes(body, name, shape, of);
    operands.retain(|size| size.starts_with('%'));
    let operands = operands.join(", ");
    writeln!(body, "    {name} = tensor.empty({operands}) : {ty}")
        .expect("write to string cannot fail");
}
