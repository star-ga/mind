// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The element types that the strict-FP scan can prove, for the values of ONE scope.

use std::collections::HashMap;

use crate::ir::{Instr, ValueId};
use crate::types::DType;

/// Value numbers restart in each function, so the module and each function has its own table.
/// A value is absent when its type cannot be proven from the scanned body, as for a parameter:
/// the body carries no type of a parameter.
#[derive(Default)]
pub(super) struct Dtypes(HashMap<ValueId, DType>);

impl Dtypes {
    /// Classify a reduction (`sum` / `mean`) by the element type of its source:
    /// - integer / Q16 → associative + commutative → NOT reassociable → strict;
    /// - IEEE float (f32/f64/f16/bf16) → reassociates at the linalg level → taint;
    /// - dtype not statically resolvable in the scanned body → fail closed to
    ///   taint (cannot PROVE the source is a non-reassociable integer, so never
    ///   claim strict for it — soundness over precision).
    pub(super) fn reduction_reassoc(&self, src: ValueId) -> bool {
        match self.0.get(&src) {
            Some(DType::I32) | Some(DType::I64) | Some(DType::Q16) => false,
            Some(DType::F32) | Some(DType::F64) | Some(DType::F16) | Some(DType::BF16) => true,
            None => true,
        }
    }

    /// Classify a tensor CONTRACTION (`dot` / `matmul` / `conv*`) by the element
    /// type of its operands — the same fail-closed, dtype-conditional rule as
    /// [`Self::reduction_reassoc`], generalized over the (2+) operands a
    /// contraction reduces over (a matmul's operands share their element type):
    /// - any operand provably IEEE float (f32/f64/f16/bf16) → reassociates → taint;
    /// - every operand provably integer / Q16 → associative + commutative
    ///   → NOT reassociable → strict;
    /// - one operand not resolvable in the scanned body → fail closed to
    ///   taint: an integer number beside it says nothing of its elements.
    pub(super) fn contraction_reassoc(&self, operands: &[ValueId]) -> bool {
        operands.iter().any(|v| self.reduction_reassoc(*v))
    }

    /// Record the element type produced by `instr`, when it can be recovered from
    /// a literal or propagated from an already-tracked source. This is a minimal,
    /// forward, best-effort recovery — enough to keep a *provably* integer
    /// reduction strict without over-tainting it; any op not covered simply
    /// leaves its result untracked, which fails closed at a downstream reduction.
    pub(super) fn record_dtype(&mut self, instr: &Instr) {
        match instr {
            // Literals carry their dtype directly.
            Instr::ConstI64(dst, _) => {
                self.0.insert(*dst, DType::I64);
            }
            Instr::ConstF64(dst, _) => {
                self.0.insert(*dst, DType::F64);
            }
            Instr::ConstTensor(dst, dtype, _, _) => {
                self.0.insert(*dst, dtype.clone());
            }
            Instr::ConstDenseTensor { dst, dtype, .. } => {
                self.0.insert(*dst, dtype.clone());
            }
            // Dtype-preserving unary / shape / reduction / activation ops:
            // the result element type equals the source element type.
            Instr::Sum { dst, src, .. }
            | Instr::Mean { dst, src, .. }
            | Instr::Relu { dst, src }
            | Instr::ReluGrad { dst, src, .. }
            | Instr::Reshape { dst, src, .. }
            | Instr::ExpandDims { dst, src, .. }
            | Instr::Squeeze { dst, src, .. }
            | Instr::Transpose { dst, src, .. }
            | Instr::Index { dst, src, .. }
            | Instr::Slice { dst, src, .. }
            | Instr::Gather { dst, src, .. } => {
                self.propagate(*dst, *src);
            }
            // Binary elementwise / contraction ops.
            Instr::BinOp { dst, lhs, rhs, .. } => {
                self.propagate_from(*dst, &[*lhs, *rhs]);
            }
            Instr::Dot { dst, a, b } | Instr::MatMul { dst, a, b } => {
                self.propagate_from(*dst, &[*a, *b]);
            }
            // #98 layer 3 (precision): the scalar `as f32`/`as f64` conversion and
            // enum-payload bit-reinterpret intrinsics produce a value of a known
            // float dtype. Recording it lets a downstream reduction over a
            // cast-produced float resolve precisely instead of failing closed to
            // an unknown-dtype taint. Sound either way (a float reduction still
            // taints); this only sharpens the dtype map. `Call` is a core variant.
            Instr::Call { dst, name, .. } => match name.as_str() {
                "__mind_conv_f32" => {
                    self.0.insert(*dst, DType::F32);
                }
                "__mind_conv_f64" | "__mind_bits_to_f64" => {
                    self.0.insert(*dst, DType::F64);
                }
                _ => {}
            },
            _ => {}
        }
    }

    /// Copy the tracked dtype of `src` onto `dst`; an unknown one leaves `dst` unknown.
    fn propagate(&mut self, dst: ValueId, src: ValueId) {
        match self.0.get(&src).cloned() {
            Some(dt) => self.0.insert(dst, dt),
            None => self.0.remove(&dst),
        };
    }

    /// A float operand decides for `dst`; an integer one only when no operand is unknown,
    /// because a whole number can scale a float tensor.
    fn propagate_from(&mut self, dst: ValueId, srcs: &[ValueId]) {
        let decides = srcs.iter().find(|s| self.reduction_reassoc(**s));
        self.propagate(dst, *decides.unwrap_or(&srcs[0]));
    }
}
