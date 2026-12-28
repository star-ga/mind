// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `b[i]` and `b[i] = v` on a fixed `bytes[N]` buffer: a byte load or store at
//! `base + i`, with a row that gives N to the bounds check of the MLIR step
//! (`src/ir/byte_index.rs`).

use super::{
    BinOp, FIXED_BYTES_SENTINEL, HashMap, IRModule, Instr, Literal, LoweringContext, TypeAnn,
    ValueId, ast, lower_expr, receiver_collection_sentinel, sum_types,
};
use crate::ast::Span;

/// What `struct_env` holds for a parameter of type `bytes[N]`: the sentinel with `[N]`.
pub(super) fn param_sentinel(ty: &TypeAnn) -> Option<String> {
    let TypeAnn::Named(name) = ty else {
        return None;
    };
    let extent = name.strip_prefix("bytes").filter(|e| e.starts_with('['))?;
    Some(format!("{FIXED_BYTES_SENTINEL}{extent}"))
}

/// Whether `struct_env` marks the name as a fixed buffer.
pub(super) fn is_param_sentinel(track: &str) -> bool {
    extent(track, FIXED_BYTES_SENTINEL).is_some()
}

/// The mark of `let b: bytes[N] = value` where a call gives the buffer. A written list is an array.
pub(super) fn made(ann: &Option<TypeAnn>, value: &ast::Node) -> Option<String> {
    let called = matches!(value, ast::Node::Call { .. } | ast::Node::MethodCall { .. });
    ann.as_ref().filter(|_| called).and_then(param_sentinel)
}

/// The type `bytes[N]` that a mark stands for.
pub(super) fn written_type(track: &str) -> Option<TypeAnn> {
    let extent = track.strip_prefix(FIXED_BYTES_SENTINEL)?;
    is_param_sentinel(track).then(|| TypeAnn::Named(format!("bytes{extent}")))
}

/// The type name that a method of a receiver with this mark is named after: N is
/// no part of it.
pub(super) fn type_name(track: &str) -> &str {
    if is_param_sentinel(track) {
        FIXED_BYTES_SENTINEL
    } else {
        track
    }
}

/// N of `<prefix>[N]`. An N above the range of an index bounds no index from above.
fn extent(name: &str, prefix: &str) -> Option<i64> {
    let digits = name.strip_prefix(prefix)?.strip_prefix('[')?;
    let digits = digits.strip_suffix(']')?.replace('_', "");
    Some(digits.parse().unwrap_or(i64::MAX))
}

/// `read` applied to the declared type of a receiver that is not a name: a field,
/// a call, or an element of an array that is a field.
pub(super) fn with_receiver_type<R>(
    receiver: &ast::Node,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
    read: impl Fn(&TypeAnn) -> Option<R>,
) -> Option<R> {
    let field_type = |node: &ast::Node| match node {
        ast::Node::FieldAccess {
            receiver: base,
            field,
            span,
        } => sum_types::declared_field_type(base, field, span, ir, struct_env, receiver_types),
        _ => None,
    };
    match receiver {
        ast::Node::FieldAccess { .. } => read(field_type(receiver)?),
        ast::Node::Call { callee, span, .. } => {
            read(crate::eval::callees::returns(callee, *span).as_ref()?)
        }
        ast::Node::IndexAccess { receiver: base, .. } => match field_type(base)? {
            TypeAnn::Generic { name, args } if name == "array" => read(args.first()?),
            _ => None,
        },
        _ => None,
    }
}

/// N of a receiver of type `bytes[N]`, from the declaration that makes it a fixed buffer.
fn length(
    receiver: &ast::Node,
    ir: &IRModule,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<i64> {
    let of_type = |ty: &TypeAnn| match ty {
        TypeAnn::Named(name) => extent(name, "bytes"),
        _ => None,
    };
    match receiver {
        ast::Node::Lit(Literal::Ident(name), _) => struct_env
            .get(name)
            .and_then(|track| extent(track, FIXED_BYTES_SENTINEL))
            .or_else(|| of_type(&crate::ir::module_const_type(name)?)),
        _ => with_receiver_type(receiver, ir, struct_env, receiver_types, of_type),
    }
}

/// The sentinel with N for a mark that names a fixed buffer: `let e = f()` and an
/// element of an array have the type name itself, `bytes[N]`.
pub(super) fn mark_sentinel(mark: &str) -> Option<String> {
    if is_param_sentinel(mark) {
        return Some(mark.to_string());
    }
    param_sentinel(&TypeAnn::Named(mark.to_string()))
}

/// A name that hides a buffer and is a buffer of unknown length: only a negative index stops.
pub(super) fn forget_length(mark: &mut String) {
    if is_param_sentinel(mark) {
        *mark = format!("{FIXED_BYTES_SENTINEL}[{}]", i64::MAX);
    }
}

/// Lower the read `receiver[index]`, or the store of `value` there, when the
/// receiver is a fixed buffer. The operands run in source order.
pub(super) fn lower_access(
    (receiver, index, value): (&ast::Node, &ast::Node, Option<&ast::Node>),
    ir: &mut IRModule,
    env: &HashMap<String, ValueId>,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<Span, String>,
    context: &mut LoweringContext,
) -> Option<ValueId> {
    if receiver_collection_sentinel(receiver, ir, struct_env, receiver_types)
        != Some(FIXED_BYTES_SENTINEL)
    {
        return None;
    }
    let len = length(receiver, ir, struct_env, receiver_types)?;
    let base = lower_expr(receiver, ir, env, struct_env, receiver_types, context);
    let at = lower_expr(index, ir, env, struct_env, receiver_types, context);
    let value = value.map(|v| lower_expr(v, ir, env, struct_env, receiver_types, context));
    let addr = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: addr,
        op: BinOp::Add,
        lhs: base,
        rhs: at,
    });
    context.byte_index.insert(addr, (at, len));
    let dst = ir.fresh();
    let (name, args) = match value {
        Some(value) => ("__mind_store_i8", vec![addr, value]),
        None => ("__mind_load_i8", vec![addr]),
    };
    ir.instrs
        .push(Instr::legacy_call(dst, name.to_string(), args));
    Some(dst)
}
