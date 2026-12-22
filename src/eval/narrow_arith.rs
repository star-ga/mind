// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Intermediate narrow-arithmetic re-masking for the tree evaluator — the
//! oracle mirror of `lower.rs::infer_narrow_arith_ty` / its
//! `mask_narrow_binop_result` + the narrow-left shift-COUNT masking.
//!
//! # The fifth declared-width locus
//!
//! An 8/16-bit binary/shift RESULT re-wraps at a width the SOURCE never
//! declares, inferred from a 3-valued operand lattice (`NarrowLat`). The
//! compiled artifact narrows it — `let a: u8 = 250; (a + 10) / 2` is **2**, the
//! intermediate `a + 10` wrapping to 4 first — while the tree evaluator carried
//! every result full width and answered **130**. Because this evaluator is the
//! `mindc test` ORACLE, that silent wide answer graded correct code wrong. This
//! module closes the divergence by mirroring the lattice and reusing
//! `declared_width`'s ONE narrow-width table (`narrow_scalar_kind` /
//! `narrow_kind` / `apply_narrow_kind`) for the masking — no second width table.
//!
//! # Faithful to `lower.rs`
//!
//! * only the 8/16-bit widths re-mask (`lower.rs::is_named_narrow_sig_ty`); the
//!   32-bit ABI wraps intermediates by a different mechanism and is NOT
//!   re-masked here — every classification below filters to `8 | 16`;
//! * a `Wide` operand (a non-narrow `i64`/`u64` var, an `as i64`/`as i32` cast)
//!   widens the whole expression — the result is NOT re-masked (#329);
//! * an integer literal is width-NEUTRAL; an all-literal expression is `Wide`;
//! * `Add`/`Sub`/`Mul`/`Div`/`Mod` JOIN both operands (any `Wide` ⇒ `Wide`;
//!   two `Narrow`s ⇒ the WIDEST, equal keeps the LEFT); `Shl`/`Shr` take the
//!   LEFT operand's width; comparisons and `And`/`Or`/`Xor` never re-mask;
//! * a narrow-left SHIFT masks the COUNT to (width-1) BEFORE shifting
//!   (`lower.rs` Finding 3: `1u8 << 8` == `1 << (8 & 7)` == 1), then re-masks
//!   the result to that width.
//!
//! # Leaves
//!
//! The registry gives the width of a declared local, and a cast gives its own. `int_types` writes
//! the type of every other operand (a call, a field, an element, a payload, a constant) as a cast
//! before the evaluator runs, so no such leaf is read here.

use super::{EvalError, Value};
use crate::ast::{BinOp, Node};

#[cfg(feature = "std-surface")]
use super::declared_width::{self, NarrowScalar};
#[cfg(feature = "std-surface")]
use crate::ast::{self, Literal, TypeAnn};

/// Re-mask an ARITHMETIC binop result (`Add`/`Sub`/`Mul`/`Div`/`Mod`) to its
/// inferred narrow width, exactly as the compiled artifact does. Comparisons
/// yield `i1`/bool and are never re-masked. A non-narrow (`Wide`/`Neutral`)
/// inference returns `value` untouched — the byte-identical all-i64 path.
#[cfg(feature = "std-surface")]
pub(crate) fn narrow_binary_result(
    op: BinOp,
    left: &Node,
    right: &Node,
    value: Value,
) -> Result<Value, EvalError> {
    let lat = match op {
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
            join(infer(left), infer(right))
        }
        // Comparisons produce bool; never truncate them.
        _ => NarrowLat::Neutral,
    };
    apply_lat(lat, value)
}

/// Non-`std-surface` builds have no narrow scalar types and their arithmetic
/// intermediate masking is a no-op (`mask_narrow_binop_result` is `dst`
/// verbatim there), so the result is returned unchanged — byte-identical.
#[cfg(not(feature = "std-surface"))]
pub(crate) fn narrow_binary_result(
    _op: BinOp,
    _left: &Node,
    _right: &Node,
    value: Value,
) -> Result<Value, EvalError> {
    Ok(value)
}

/// Mask a SHIFT COUNT to (left-operand width - 1) BEFORE the shift when the
/// LEFT operand is a narrow (8/16-bit) value — the artifact masks the count mod
/// the DECLARED width, so `1u8 << 8` shifts by `8 & 7 == 0` and stays 1. The
/// count IS masked here (this is not a post-shift result mask); a wide/neutral
/// left, or a non-shift op, returns `count` unchanged. Only reachable in
/// `std-surface` (the `Node::Bitwise` variant is itself `std-surface`-gated).
#[cfg(feature = "std-surface")]
pub(crate) fn narrow_shift_count(op: ast::BitOp, left: &Node, count: i64) -> i64 {
    match op {
        ast::BitOp::Shl | ast::BitOp::Shr => match infer(left) {
            NarrowLat::Narrow(kind) => count & ((width_of(kind) as i64) - 1),
            NarrowLat::Wide | NarrowLat::Neutral => count,
        },
        // The count concept applies only to shifts; `And`/`Or`/`Xor` use the
        // right operand as a VALUE, which must never be masked.
        ast::BitOp::And | ast::BitOp::Or | ast::BitOp::Xor => count,
    }
}

/// Re-mask a SHIFT result (`Shl`/`Shr`) to the LEFT operand's inferred narrow
/// width (Finding 3). `And`/`Or`/`Xor` keep in-range narrow operands in range
/// and are never re-masked. Only reachable in `std-surface`.
#[cfg(feature = "std-surface")]
pub(crate) fn narrow_shift_result(
    op: ast::BitOp,
    left: &Node,
    value: Value,
) -> Result<Value, EvalError> {
    let lat = match op {
        ast::BitOp::Shl | ast::BitOp::Shr => infer(left),
        ast::BitOp::And | ast::BitOp::Or | ast::BitOp::Xor => NarrowLat::Neutral,
    };
    apply_lat(lat, value)
}

/// The evaluator mirror of `lower.rs::NarrowLat`. Carries the resolved
/// `NarrowScalar` (width + signedness) rather than a `TypeAnn`, because the
/// only things done with it are a width JOIN and a mask.
#[cfg(feature = "std-surface")]
#[derive(Clone, Copy)]
enum NarrowLat {
    Narrow(NarrowScalar),
    Wide,
    Neutral,
}

/// Join two operand lattice values (`lower.rs::join_narrow_lat`): any `Wide` ⇒
/// `Wide`; two `Narrow`s ⇒ the WIDEST (equal width keeps the LEFT for
/// stability); `Narrow` + `Neutral` ⇒ that `Narrow`; all-`Neutral` ⇒ `Wide`.
#[cfg(feature = "std-surface")]
fn join(l: NarrowLat, r: NarrowLat) -> NarrowLat {
    use NarrowLat::*;
    match (l, r) {
        (Wide, _) | (_, Wide) => Wide,
        (Narrow(a), Narrow(b)) => {
            if width_of(b) > width_of(a) {
                Narrow(b)
            } else {
                Narrow(a)
            }
        }
        (Narrow(a), Neutral) | (Neutral, Narrow(a)) => Narrow(a),
        (Neutral, Neutral) => Wide,
    }
}

/// Classify an operand subtree (`lower.rs::infer_narrow_arith_ty`). A narrow
/// LOCAL ⇒ `Narrow`; any other variable ⇒ `Wide` (a wide var widens the
/// arithmetic — the #329 fix). An integer literal is `Neutral`. A narrow `as`
/// cast ⇒ `Narrow`; a wide cast ⇒ `Wide`. Nested arithmetic joins; a shift
/// carries the LEFT width. Every other leaf is `Neutral`.
#[cfg(feature = "std-surface")]
fn infer(node: &Node) -> NarrowLat {
    match node {
        Node::Lit(Literal::Ident(name), _) => match local_kind(name) {
            Some(kind) => NarrowLat::Narrow(kind),
            None => NarrowLat::Wide,
        },
        Node::Lit(Literal::Int(_), _) => NarrowLat::Neutral,
        Node::Paren(inner, _) => infer(inner),
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
            left,
            right,
            ..
        } => join(infer(left), infer(right)),
        Node::Bitwise {
            op: ast::BitOp::Shl | ast::BitOp::Shr,
            left,
            ..
        } => infer(left),
        // A narrow `as u8`/`as u16` cast ⇒ `Narrow`; ANY other cast target (a
        // wide `i64`/`i32`/`u32`, an unresolved type) ⇒ `Wide` — the explicit
        // widen forces the whole arithmetic wide (#329). Mirrors `lower.rs`
        // `classify(Some(ty), Wide)`; the Neutral fallback here silently
        // OVER-narrowed `a_u8 + (10 as i64)` to 4 instead of widening to 260.
        Node::As { ty, .. } => classify_wide(cast_kind(ty)),
        // The width of every other operand is written as a cast (`int_types`).
        _ => NarrowLat::Neutral,
    }
}

/// The `lower.rs` `classify(Some(ty), Wide)` arm for an `as` cast: a resolved
/// narrow (8/16-bit) target ⇒ `Narrow`; ANY other cast target (a wide
/// `i64`/`i32`/`u32`, an unresolved type) ⇒ `Wide`. NOT `Neutral`: a wide cast
/// must WIDEN the whole arithmetic (#329), so `let a: u8 = 250; a + (10 as i64)`
/// stays 260 (join(Narrow, Wide) = Wide, no re-mask) rather than re-masking to
/// u8 (4, from join(Narrow, Neutral) = Narrow).
#[cfg(feature = "std-surface")]
fn classify_wide(kind: Option<NarrowScalar>) -> NarrowLat {
    match kind {
        Some(kind) => NarrowLat::Narrow(kind),
        None => NarrowLat::Wide,
    }
}

/// Apply an inferred lattice value to the computed result. A `Narrow` width
/// masks an `Int` through `declared_width::apply_narrow_kind`; a `Narrow`
/// inference over a non-`Int` value is REFUSED (fail-closed — the one thing
/// this layer must never do is answer at full width). `Wide`/`Neutral` pass
/// through untouched.
#[cfg(feature = "std-surface")]
fn apply_lat(lat: NarrowLat, value: Value) -> Result<Value, EvalError> {
    match lat {
        NarrowLat::Narrow(kind) => match value {
            Value::Int(n) => Ok(Value::Int(declared_width::apply_narrow_kind(n, kind))),
            other => Err(EvalError::UnsupportedMsg(format!(
                "intermediate arithmetic inferred a narrow `{}` width, but evaluation produced a \
                 {}, which this evaluator cannot materialise at that width; refusing rather than \
                 answering at full width",
                kind_name(kind),
                value_kind(&other)
            ))),
        },
        NarrowLat::Wide | NarrowLat::Neutral => Ok(value),
    }
}

/// Width of a resolved narrow kind, for the join's widest-wins comparison.
#[cfg(feature = "std-surface")]
fn width_of(kind: NarrowScalar) -> u32 {
    match kind {
        NarrowScalar::Signed(w) | NarrowScalar::Unsigned(w) => w,
    }
}

/// A resolved narrow kind, filtered to the 8/16-bit arith admitted set
/// (`lower.rs::is_named_narrow_sig_ty` — the 32-bit widths are deliberately
/// excluded from intermediate re-masking).
#[cfg(feature = "std-surface")]
fn arith_admitted(kind: Option<NarrowScalar>) -> Option<NarrowScalar> {
    kind.filter(|&k| matches!(width_of(k), 8 | 16))
}

/// Human name of a `Value` kind, for the fail-closed refusal message (never
/// dumps a whole tensor/struct into the diagnostic).
#[cfg(feature = "std-surface")]
fn value_kind(v: &Value) -> &'static str {
    match v {
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Str(_) => "string",
        Value::Tuple(_) => "array/tuple",
        Value::Array(_) => "array",
        Value::Tensor(_) => "tensor",
        Value::GradMap(_) => "gradient map",
        Value::Enum { .. } => "enum variant",
        Value::Struct { .. } => "struct",
    }
}

/// Source spelling of a narrow kind, for the fail-closed refusal message.
#[cfg(feature = "std-surface")]
fn kind_name(kind: NarrowScalar) -> String {
    match kind {
        NarrowScalar::Signed(w) => format!("i{w}"),
        NarrowScalar::Unsigned(w) => format!("u{w}"),
    }
}

/// The recorded narrow kind of a scalar local, filtered to the 8/16-bit arith
/// admitted set. Reads `declared_width`'s narrow-locals registry, so the
/// lattice never keeps a second copy of which locals are narrow.
#[cfg(feature = "std-surface")]
fn local_kind(name: &str) -> Option<NarrowScalar> {
    let kind = declared_width::NARROW_LOCALS.with(|m| {
        let map = m.borrow();
        if map.is_empty() {
            None
        } else {
            map.get(name).copied()
        }
    });
    arith_admitted(kind)
}

/// The narrow kind of an `as`-cast TARGET, alias-resolved and filtered to the
/// 8/16-bit arith admitted set — `x as u8` ⇒ `Narrow(u8)`, `x as i32`/`i64` ⇒
/// wide. Reuses the shared `narrow_scalar_kind` table; no second table.
#[cfg(feature = "std-surface")]
fn cast_kind(ty: &TypeAnn) -> Option<NarrowScalar> {
    let resolved = super::type_aliases::resolve_active(ty);
    arith_admitted(declared_width::narrow_scalar_kind(&resolved))
}
