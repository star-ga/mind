// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A raw load or store of one word of a record: `__mind_load_i64(r + n)` and
//! `__mind_store_i64(r + n, x)`, with `n` any integer that the program computes.
//!
//! In the compiled build a record is an address, and each field stands at the byte offset that
//! the declaration of its struct gives it: std grows a string and a map by such stores, so that
//! every name of the record sees the change. The evaluator holds a record and no address, so the
//! access goes to the field at that offset ([`layouts`]). Where that field is not known for sure,
//! or is no integer word, the access is an error: it never reaches another field.

use crate::ast::{BinOp, Literal, Node, Span};

use super::{Env, EvalError, ExecMode, Record, TensorEnv, Value, eval_value_expr_mode};
use crate::eval::{EvalBindingKind, eval_bound_symbol};

mod layouts;
pub(super) use layouts::{DeclaredWordsGuard, install};

/// `place` without what is added to it: `r` of `r + a + b`.
fn base_of(place: &Node) -> &Node {
    match place {
        Node::Paren(inner, _) => base_of(inner),
        Node::Binary {
            op: BinOp::Add,
            left,
            ..
        } => base_of(left),
        base => base,
    }
}

/// A name or a field of one: to read it changes nothing.
fn is_read(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Ident(_), _) => true,
        Node::FieldAccess { receiver, .. } => is_read(receiver),
        _ => false,
    }
}

/// Is the name at `span` a constant of another module? It is read before a local of its name, as
/// everywhere in the evaluator.
fn imported(span: Span) -> bool {
    eval_bound_symbol(span, EvalBindingKind::Value).is_some()
}

/// The record that `node`, a name or a field, holds in `env`, or the value of such a field,
/// without an evaluation.
fn held(node: &Node, env: &Env) -> Option<Value> {
    match node {
        Node::Lit(Literal::Ident(name), span) => match env.get(name) {
            Some(record @ Value::Struct { .. }) if !imported(*span) => Some(record.clone()),
            _ => None,
        },
        Node::FieldAccess {
            receiver, field, ..
        } => match held(receiver, env)? {
            Value::Struct { fields, .. } => fields.get(field),
            _ => None,
        },
        _ => None,
    }
}

/// The record that `base` denotes; `None` when it denotes something else.
fn record_at(
    base: &Node,
    env: &Env,
    tensor_env: &TensorEnv,
    mode: ExecMode,
) -> Result<Option<(String, Record)>, EvalError> {
    let value = match base {
        // An address is the usual case: it costs one look at the name and no copy.
        Node::Lit(Literal::Ident(name), span) => match env.get(name) {
            Some(Value::Struct { name, fields }) if !imported(*span) => {
                return Ok(Some((name.clone(), fields.clone())));
            }
            Some(Value::Struct { .. }) => eval_value_expr_mode(base, env, tensor_env, mode)?,
            _ => return Ok(None),
        },
        field => match held(field, env) {
            Some(value) => value,
            None => eval_value_expr_mode(field, env, tensor_env, mode)?,
        },
    };
    Ok(match value {
        Value::Struct { name, fields } => Some((name, fields)),
        _ => None,
    })
}

/// The sum of what `place` adds to its base, each term evaluated one time, from the left.
fn offset_of(
    callee: &str,
    place: &Node,
    env: &Env,
    tensor_env: &TensorEnv,
    mode: ExecMode,
) -> Result<i64, EvalError> {
    match place {
        Node::Paren(inner, _) => offset_of(callee, inner, env, tensor_env, mode),
        Node::Binary {
            op: BinOp::Add,
            left,
            right,
            ..
        } => {
            let before = offset_of(callee, left, env, tensor_env, mode.clone())?;
            let sum = match eval_value_expr_mode(right, env, tensor_env, mode)? {
                Value::Int(more) => before.checked_add(more),
                _ => None,
            };
            sum.ok_or_else(|| {
                EvalError::UnsupportedMsg(format!(
                    "{callee}: the offset from a record is no integer of 64 bits"
                ))
            })
        }
        _ => Ok(0),
    }
}

/// Is `handle` a record itself, `r` or `r as i64`? The build frees its block; the evaluator holds
/// none, so to give it back is no work.
fn is_whole_record(
    handle: &Node,
    env: &Env,
    tensor_env: &TensorEnv,
    mode: ExecMode,
) -> Result<bool, EvalError> {
    match handle {
        Node::Paren(inner, _) | Node::As { expr: inner, .. } => {
            is_whole_record(inner, env, tensor_env, mode)
        }
        base => Ok(is_read(base) && record_at(base, env, tensor_env, mode)?.is_some()),
    }
}

/// The access of `callee` when its place is in a record; `None` for every other call, which
/// keeps its meaning.
pub(crate) fn raw_field_access(
    callee: &str,
    args: &[Node],
    env: &Env,
    tensor_env: &TensorEnv,
    mode: ExecMode,
) -> Result<Option<Value>, EvalError> {
    if let ("__mind_free", [handle]) = (callee, args) {
        return Ok(is_whole_record(handle, env, tensor_env, mode)?.then_some(Value::Int(0)));
    }
    let (place, value) = match (callee, args) {
        ("__mind_load_i64", [place]) => (place, None),
        ("__mind_store_i64", [place, value]) => (place, Some(value)),
        _ => return Ok(None),
    };
    let base = base_of(place);
    if !is_read(base) {
        return Ok(None);
    }
    let Some((name, record)) = record_at(base, env, tensor_env, mode.clone())? else {
        return Ok(None);
    };
    let offset = offset_of(callee, place, env, tensor_env, mode.clone())?;
    let field = layouts::field_at(&name, &record.fields(), offset)
        .map_err(|why| EvalError::UnsupportedMsg(format!("{callee}: {why}")))?;
    let refused = |why: &str| {
        EvalError::UnsupportedMsg(format!("{callee}: field `{field}` of `{name}` {why}"))
    };
    // A field that holds a record or a text holds its address in the build: a test has none.
    let no_word = "holds no integer in a test run: read it by its name";
    let Some(value) = value else {
        return match record.get(&field) {
            Some(word @ Value::Int(_)) => Ok(Some(word)),
            _ => Err(refused(no_word)),
        };
    };
    let stored = eval_value_expr_mode(value, env, tensor_env, mode)?;
    // A field that holds something else keeps it: the stored word would not be read back as it.
    if !matches!(record.get(&field), Some(Value::Int(_))) {
        return Err(refused(no_word));
    }
    if matches!(stored, Value::Int(_)) && record.set(&field, stored) {
        return Ok(Some(Value::Int(0)));
    }
    Err(refused("takes an integer"))
}
