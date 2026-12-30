// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Return and condition checks that need the enclosing function contract.
//! Kept separate from the main checker so the size ratchet does not force
//! contract validation into the already large module.
//!
//! A missing `ValueType` is intentionally not treated as a unit contract here:
//! ordinary MIND functions may omit `-> T` and infer the legacy i64 ABI. The
//! opt-in canonical source bridge applies its stricter unit/implicit-return
//! boundary after resolving the defining declaration.

#[cfg(feature = "std-surface")]
mod bytes_ends;
#[cfg(feature = "std-surface")]
mod grad_names;
#[cfg(feature = "std-surface")]
mod place_roots;
#[cfg(feature = "std-surface")]
pub(super) mod unit_values;
#[cfg(feature = "std-surface")]
pub(super) mod valueless;

use crate::ast::Node;

use super::{
    COND_TYPE_MISMATCH_CODE, Pretty, RETURN_TYPE_MISMATCH_CODE, TypeEnv, ValueType,
    cond_is_boolean_intent, describe_value_type, diag_from_span, infer_expr, is_float_scalar,
    is_int_scalar, pattern_bound_idents,
};

/// Refuse each form with no value where one is needed, each unknown name in the `wrt` of a
/// function, a record literal that does not name each field one time, and a `bytes` of two kinds: the
/// type check, the native bridge and `mindc test` ask this. The result is the places of the forms
/// with no value.
#[cfg(feature = "std-surface")]
pub(super) fn check_forms(
    module: &crate::ast::Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) -> Vec<crate::ast::Span> {
    let valueless = unit_values::check(module, src, file, errs);
    grad_names::check(module, src, file, errs);
    valueless::check(module, src, file, errs);
    place_roots::check(module, src, file, errs);
    bytes_ends::check(module, src, file, errs);
    valueless
}

/// Is `message` a report of [`check_forms`]?
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
pub(super) fn is_form(message: &str) -> bool {
    unit_values::is_no_value(message)
        || grad_names::is_unknown_tensor(message)
        || valueless::is_literal(message)
        || place_roots::is_change(message)
        || bytes_ends::is_two_kinds(message)
}

/// Early check-phase diagnostics that need the enclosing function's declared
/// return type in scope (E2010) or that inspect condition position (E2011).
/// Walks the function body's statement positions, recursing through control
/// flow but stopping at nested `FnDef`s (which carry their own return type).
/// Uses `env` = params + module symbols, without each name that a local binding
/// hides from there on: a value that can't be resolved yields `Err` from
/// `infer_expr` and is skipped, so this only ever fires on confidently-typed
/// expressions — no false positives on locals. Additive: it only pushes E2010/E2011 on the sound conditions
/// documented at each code constant.
pub(super) fn check_return_and_cond_types(
    stmts: &[Node],
    ret_ty: Option<&ValueType>,
    env: &TypeEnv,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut left: Option<TypeEnv> = None;
    for stmt in stmts {
        let env = left.as_ref().unwrap_or(env);
        check_return_and_cond_node(stmt, ret_ty, env, src, file, errs);
        let names = match stmt {
            Node::Let { name, .. } => std::slice::from_ref(name),
            Node::LetTuple { names, .. } => names,
            _ => continue,
        };
        if let Some(rest) = without(env, names) {
            left = Some(rest);
        }
    }
}

/// `env` without `names`, which are bound again; `None` when it holds none of them.
fn without(env: &TypeEnv, names: &[String]) -> Option<TypeEnv> {
    names.iter().any(|name| env.contains_key(name)).then(|| {
        let mut rest = env.clone();
        names.iter().for_each(|name| _ = rest.remove(name));
        rest
    })
}

/// A returned expression whose value is a truth value whatever its operand
/// class: `infer_expr` reports `f64 <= f64` as `ScalarF64` (the operand class),
/// so `return a <= b;` in a `-> bool` fn must not read as returning a float.
/// Parentheses are looked through; a comparison, `&&`/`||` or `!` denotes a
/// boolean, anything else (a float call, a float binding) still falls to
/// `infer_expr`, so a genuine float returned from an int/bool fn stays E2010.
fn denotes_truth_value(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => denotes_truth_value(inner),
        other => cond_is_boolean_intent(other),
    }
}

fn check_cond_type(
    cond: &Node,
    env: &TypeEnv,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if denotes_truth_value(cond) {
        return;
    }
    if let Ok((vt, _)) = infer_expr(cond, env) {
        if is_float_scalar(&vt) {
            errs.push(diag_from_span(
                src,
                file,
                format!(
                    "condition must be a boolean or integer expression, but this is {}",
                    describe_value_type(&vt)
                ),
                cond.span(),
                COND_TYPE_MISMATCH_CODE,
            ));
        }
    }
}

fn check_return_and_cond_node(
    node: &Node,
    ret_ty: Option<&ValueType>,
    env: &TypeEnv,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    match node {
        Node::Return { value, .. } => match (ret_ty, value) {
            (Some(rt), Some(v)) if is_int_scalar(rt) && !denotes_truth_value(v) => {
                if let Ok((vt, _)) = infer_expr(v, env) {
                    if is_float_scalar(&vt) {
                        errs.push(diag_from_span(
                            src,
                            file,
                            format!(
                                "return type mismatch: function returns {} but this returns {}",
                                describe_value_type(rt),
                                describe_value_type(&vt)
                            ),
                            v.span(),
                            RETURN_TYPE_MISMATCH_CODE,
                        ));
                    }
                }
            }
            _ => {}
        },
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            check_cond_type(cond, env, src, file, errs);
            check_return_and_cond_types(then_branch, ret_ty, env, src, file, errs);
            if let Some(eb) = else_branch {
                check_return_and_cond_types(eb, ret_ty, env, src, file, errs);
            }
        }
        #[cfg(feature = "std-surface")]
        Node::While { cond, body, .. } => {
            check_cond_type(cond, env, src, file, errs);
            check_return_and_cond_types(body, ret_ty, env, src, file, errs);
        }
        Node::For { var, body, .. } | Node::ForEach { var, body, .. } => {
            let rest = without(env, std::slice::from_ref(var));
            let env = rest.as_ref().unwrap_or(env);
            check_return_and_cond_types(body, ret_ty, env, src, file, errs);
        }
        Node::Block { stmts, .. } => {
            check_return_and_cond_types(stmts, ret_ty, env, src, file, errs);
        }
        Node::Match { arms, .. } => {
            for arm in arms {
                let mut names = Vec::new();
                pattern_bound_idents(&arm.pattern, &mut names);
                let rest = without(env, &names);
                let env = rest.as_ref().unwrap_or(env);
                if let Some(guard) = &arm.guard {
                    check_cond_type(guard, env, src, file, errs);
                }
                check_return_and_cond_node(&arm.body, ret_ty, env, src, file, errs);
            }
        }
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => {
            check_return_and_cond_types(body, ret_ty, env, src, file, errs);
        }
        // Nested function definitions carry their own return type; the outer
        // `ret_ty` does not apply, so do not descend into them here.
        _ => {}
    }
}
