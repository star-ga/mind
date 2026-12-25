// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The numeric index of a tuple, `t.N`, in lowering.
//!
//! The parser gives it as a field access whose field is a number. The integer pass
//! (`int_types`) writes the tuple type on the receiver, `(t as (i64, u32)).1`, for a tuple with
//! no annotation too. A receiver of unknown type is refused by name: a read of a guessed type
//! would be a silent wrong value.

use super::fixed_array_struct::refuse_unrepresentable_field;
use super::{
    HashMap, LoweringContext, NARROW_LOCALS, lower_expr, mask_narrow_let, scalar_float_cast_width,
};
use crate::ast::{self, Literal, TypeAnn};
use crate::eval::narrow_scan::is_tuple_ann_ty;
use crate::ir::{BinOp, IRModule, Instr, ValueId};

/// The address of a tuple is that of its slots, 8 bytes each. The value of a slot takes its
/// declared type again (`mask_narrow_let`): a `u64` compares unsigned, a narrow one has its width.
pub(super) fn lower_tuple_index(
    (receiver, field, span): (&ast::Node, &str, &ast::Span),
    ir: &mut IRModule,
    env: &HashMap<String, ValueId>,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
    context: &mut LoweringContext,
) -> ValueId {
    let Some(TypeAnn::Tuple { elements }) = resolve_numeric_field_receiver_ty(receiver) else {
        let operation = "tuple index on a value without a declared tuple annotation";
        return refuse_unrepresentable_field(ir, context, operation, span);
    };
    let at = field.parse::<usize>().ok();
    let Some((at, ty)) = at.and_then(|at| Some((at, elements.get(at)?))) else {
        let operation = "tuple index that is out of bounds";
        return refuse_unrepresentable_field(ir, context, operation, span);
    };
    // A tuple literal stores each slot as an integer: the back end builds none with a float.
    if elements
        .iter()
        .any(|ty| scalar_float_cast_width(ty).is_some())
    {
        let operation = "tuple index on a tuple with a float element";
        return refuse_unrepresentable_field(ir, context, operation, span);
    }
    // The written type is no conversion: a tuple is its address.
    let tuple = match receiver {
        ast::Node::As { expr, .. } => expr,
        other => other,
    };
    let base = lower_expr(tuple, ir, env, struct_env, receiver_types, context);
    // A tuple of one element has no record: its value is the element (`one_tuple`).
    if elements.len() == 1 {
        return mask_narrow_let(ir, &Some(ty.clone()), base);
    }
    let address = if at == 0 {
        base
    } else {
        let offset = ir.fresh();
        ir.instrs.push(Instr::ConstI64(offset, (at as i64) * 8));
        let sum = ir.fresh();
        ir.instrs.push(Instr::BinOp {
            dst: sum,
            op: BinOp::Add,
            lhs: base,
            rhs: offset,
        });
        sum
    };
    let loaded = ir.fresh();
    let load = "__mind_load_i64".to_string();
    ir.instrs
        .push(Instr::legacy_call(loaded, load, vec![address]));
    mask_narrow_let(ir, &Some(ty.clone()), loaded)
}

/// PR #216 review finding 2 — resolve the DECLARED `TypeAnn` of a numeric
/// tuple-index receiver expression, recursively, so a CHAINED index `t.0.1`
/// resolves its element type.
///
/// A tuple `(a, b, …)` is lowered as an all-i64 heap record (`__mind_alloc(8*n)`,
/// element `i` at offset `8*i`, the tuple VALUE being the base pointer). A NESTED
/// element is stored as ITS base pointer at the parent's slot, so `t.0` on a
/// nested-tuple-typed `t` loads the inner tuple's pointer and `t.0.1` loads at
/// `+8` from there. The address chain is produced automatically by
/// `lower_expr(receiver, …)` recursing through this same FieldAccess arm; this
/// helper only recovers the element TYPE list at each level.
///
/// Resolution:
/// - `Ident(nm)` — the receiver's own declared annotation from `NARROW_LOCALS`
///   (a `let t: (…, …) = …` records a `TypeAnn::Tuple`).
/// - numeric `FieldAccess { receiver, field }` — resolve `receiver`'s type, and
///   if it is a `Tuple`, index `field` into its elements (the inner element type).
/// - `Paren(inner)` — transparent.
/// - `inner as (…, …)` — the type that the integer pass writes on any other receiver.
///
/// Returns `None` for any receiver whose tuple type cannot be established, so the
/// caller FAILS LOUDLY (never falls through to a silent-miscompile placeholder).
pub(super) fn resolve_numeric_field_receiver_ty(node: &ast::Node) -> Option<TypeAnn> {
    match node {
        ast::Node::Lit(Literal::Ident(nm), _) => {
            NARROW_LOCALS.with(|n| n.borrow().get(nm).cloned())
        }
        ast::Node::Paren(inner, _) => resolve_numeric_field_receiver_ty(inner),
        ast::Node::As { ty, .. } if is_tuple_ann_ty(ty) => Some(ty.clone()),
        ast::Node::FieldAccess {
            receiver, field, ..
        } if !field.is_empty() && field.bytes().all(|b| b.is_ascii_digit()) => {
            let elements = match resolve_numeric_field_receiver_ty(receiver)? {
                TypeAnn::Tuple { elements } => elements,
                _ => return None,
            };
            let idx: usize = field.parse().ok()?;
            elements.get(idx).cloned()
        }
        _ => None,
    }
}
