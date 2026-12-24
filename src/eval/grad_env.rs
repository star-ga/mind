// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which binding of a tensor name an expression of `grad(...)` reads.
//!
//! The gradient builder expands a name into the expression that gave its
//! value. That is right only while each name of the expression still has the
//! binding that it had then. Every binding has a number; an expression that
//! reads a name with a later one is refused.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ast::{Literal, Node};
use crate::type_checker::nerve_walk::{any, walk};

use super::autodiff::TensorEnvEntry;
use super::{EvalError, TensorVal, Value};

/// The number of a binding that no expression may read.
const FORGOTTEN: usize = usize::MAX;

/// An input: a tensor that is computed from no other tensor.
pub(super) fn leaf(value: &TensorVal) -> TensorEnvEntry {
    static BINDINGS: AtomicUsize = AtomicUsize::new(0);
    TensorEnvEntry {
        value: value.clone(),
        expr: None,
        born: BINDINGS.fetch_add(1, Ordering::Relaxed),
    }
}

/// The binding of `value`. `source` gave it; it is kept when it may read a
/// tensor: by its name, in a value that holds others (a tuple, an array, a
/// struct, an enum), or in a function.
pub(super) fn bound(
    value: &TensorVal,
    source: &Node,
    values: &HashMap<String, Value>,
) -> TensorEnvEntry {
    let plain = |value: &Value| matches!(value, Value::Int(_) | Value::Float(_) | Value::Str(_));
    let reads = |node: &Node| match node {
        Node::Lit(Literal::Ident(name), _) => values.get(name).is_some_and(|v| !plain(v)),
        Node::Call { callee, .. } => !callee.starts_with("tensor."),
        Node::MethodCall { .. } => true,
        _ => false,
    };
    let expr = any(source, &reads).then(|| source.clone());
    TensorEnvEntry {
        expr,
        ..leaf(value)
    }
}

/// A tensor that a loop or a branch assigns has no expression to follow. (An
/// assignment that stands alone binds its name again right after this.)
pub(super) fn forget_assigned(statement: &Node, tensors: &mut HashMap<String, TensorEnvEntry>) {
    if matches!(statement, Node::FnDef(..)) {
        return;
    }
    walk(statement, &mut |node: &Node| {
        if let Node::Assign { name, .. } = node {
            if let Some(entry) = tensors.get_mut(name) {
                entry.born = FORGOTTEN;
            }
        }
    });
}

/// Refuse a loss that reads, directly or through another name, a tensor that
/// was bound again after the expression that reads it.
pub(super) fn refuse_rebound(
    loss: &Node,
    values: &HashMap<String, Value>,
    tensors: &HashMap<String, TensorEnvEntry>,
) -> Result<(), EvalError> {
    let mut open = vec![(loss, FORGOTTEN)];
    let mut seen = BTreeSet::new();
    while let Some((expr, reader)) = open.pop() {
        let mut names = Vec::new();
        walk(expr, &mut |node| {
            if let Node::Lit(Literal::Ident(name), _) = node {
                names.push(name);
            }
        });
        for name in names {
            let Some(entry) = tensors.get(name) else {
                continue;
            };
            let moved = match values.get(name) {
                Some(Value::Tensor(now)) => *now != entry.value,
                Some(_) => true,
                None => false,
            };
            if moved || entry.born >= reader {
                return Err(EvalError::UnsupportedMsg(format!(
                    "grad(): `{name}` was bound again, so the expression that reads it cannot be followed; give the new value another name"
                )));
            }
            if let Some(source) = &entry.expr {
                if seen.insert(name) {
                    open.push((source, entry.born));
                }
            }
        }
    }
    Ok(())
}
