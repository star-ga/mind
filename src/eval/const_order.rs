// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The constants of a module, each evaluated when it is first read.
//!
//! A constant may read one that stands below it (`const A: i64 = 1 + B; const B: i64 = 2;`), as
//! in a compiled program, where the value of a constant is written in place of its name.
//
// Rust today; the MIND replacement is the evaluator of the self-hosted compiler.

use std::cell::RefCell;
use std::collections::HashMap;

use super::{
    CONST_TABLE, EvalError, EvalOwnerGuard, ExecMode, Value, declared_width, eval_value_expr_mode,
    symbol_display_name, symbol_owner,
};
use crate::ast::{Module, Node};

struct Pending {
    mode: ExecMode,
    /// The constants that are not evaluated yet; `None` while the value is evaluated.
    values: HashMap<String, Option<Node>>,
}

thread_local! {
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
}

/// Gives back the constants of the enclosing evaluation, also when an initializer fails.
struct PendingGuard(Option<Pending>);

impl Drop for PendingGuard {
    fn drop(&mut self) {
        PENDING.with(|p| *p.borrow_mut() = self.0.take());
    }
}

/// Evaluate and register every top-level `const`, in source order as far as no constant reads a
/// later one. The function table is installed before, so an initializer may call a function. An
/// initializer that can not be evaluated is an error, never a silent 0. Returns the previous
/// table, which the install site discards.
pub(super) fn install(m: &Module, mode: ExecMode) -> Result<HashMap<String, Value>, EvalError> {
    let prev = CONST_TABLE.with(|t| std::mem::take(&mut *t.borrow_mut()));
    let consts = || {
        m.items.iter().filter_map(|item| match item {
            Node::Const {
                name, value, ty, ..
            } => Some((name, value, ty)),
            _ => None,
        })
    };
    let values = consts()
        .map(|(name, value, ty)| {
            let value = super::const_width::at_declared_width(value, ty.as_ref());
            (name.clone(), Some(value.into_owned()))
        })
        .collect();
    let _outer = PendingGuard(PENDING.with(|p| p.replace(Some(Pending { mode, values }))));
    for (name, ..) in consts() {
        read(name)?;
    }
    Ok(prev)
}

/// The value of the constant with the table key `key`; evaluated now when nothing read it before.
pub(super) fn read(key: &str) -> Result<Option<Value>, EvalError> {
    if let Some(value) = CONST_TABLE.with(|t| t.borrow().get(key).cloned()) {
        return Ok(Some(value));
    }
    let taken = PENDING.with(|p| {
        let mut pending = p.borrow_mut();
        let pending = pending.as_mut()?;
        let value = pending.values.get_mut(key)?.take();
        Some((value, pending.mode.clone()))
    });
    let Some((value, mode)) = taken else {
        return Ok(None);
    };
    let display_name = symbol_display_name(key);
    let Some(value) = value else {
        return Err(EvalError::UnsupportedMsg(format!(
            "const `{display_name}` is defined through itself"
        )));
    };
    // The names of the value are those of its module, not of the function that reads it.
    let _owner = EvalOwnerGuard::enter(symbol_owner(key));
    let _narrow = declared_width::enter_function_scope();
    let value = eval_value_expr_mode(&value, &HashMap::new(), &HashMap::new(), mode)
        .map_err(|error| error.of_const(display_name))?;
    CONST_TABLE.with(|t| t.borrow_mut().insert(key.to_string(), value.clone()));
    Ok(Some(value))
}
