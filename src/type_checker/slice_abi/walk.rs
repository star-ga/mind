// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One walk over the bodies of an `if`, a `match`, a block and a region, as statements and in the
//! place of a value, and over the names of a tuple `let`.
//!
//! In the place of a value the bodies were read as plain expressions, so a `let` there bound
//! nothing: a list made in such a body had no proof, and an outer list kept its proof under a new
//! binding of its name. A tuple `let` bound nothing anywhere.
//
// Rust today; the MIND replacement is the slice-provenance pass of the self-hosted checker.

use std::collections::BTreeSet;

use super::provenance::{expr_kind, expr_type, stmt_guarantees_return};
use super::stored::foreign::assigned;
use super::{
    Env, HandleKind, SLICE_CAPABILITY_CODE, check_expr, check_stmts, confident_scalar_class,
    declared_kind, merge_flow, reject_borrowed_control, remove_pattern_bindings, report,
    scalar_class_of_ann, value_contains_borrow,
};
use crate::ast::{Node, Span, TypeAnn};
use crate::diagnostics::Diagnostic;

/// Walk the statements of the bodies of `node` and join what they leave behind.
pub(super) fn check_flow(
    node: &Node,
    env: &mut Env,
    expected_return: Option<&TypeAnn>,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    match node {
        Node::If {
            cond,
            then_branch,
            else_branch,
            ..
        } => {
            reject_borrowed_control(cond, env, "a condition", src, file, errs);
            check_expr(cond, env, expected_return, src, file, errs);
            let mut left = env.clone();
            check_stmts(then_branch, &mut left, expected_return, src, file, errs);
            let mut right = env.clone();
            if let Some(branch) = else_branch {
                check_stmts(branch, &mut right, expected_return, src, file, errs);
            }
            let mut flows = Vec::new();
            if !then_branch.iter().any(stmt_guarantees_return) {
                flows.push(left);
            }
            if !else_branch
                .as_ref()
                .is_some_and(|branch| branch.iter().any(stmt_guarantees_return))
            {
                flows.push(right);
            }
            let mut names = assigned(then_branch);
            names.extend(assigned(else_branch.as_deref().unwrap_or_default()));
            join(env, &flows, &names);
        }
        Node::Block { stmts, .. } => {
            let mut inner = env.clone();
            check_stmts(stmts, &mut inner, expected_return, src, file, errs);
            join(env, &[inner], &assigned(stmts));
        }
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => {
            let mut inner = env.clone();
            check_stmts(body, &mut inner, expected_return, src, file, errs);
            join(env, &[inner], &assigned(body));
        }
        Node::Match {
            scrutinee, arms, ..
        } => {
            reject_borrowed_control(scrutinee, env, "a match scrutinee", src, file, errs);
            check_expr(scrutinee, env, expected_return, src, file, errs);
            let entry = env.clone();
            let mut branches = vec![entry.clone()];
            for arm in arms {
                let mut arm_env = entry.clone();
                remove_pattern_bindings(&arm.pattern, &mut arm_env, arm.body.span());
                if let Some(guard) = &arm.guard {
                    reject_borrowed_control(guard, &arm_env, "a match guard", src, file, errs);
                    check_expr(guard, &mut arm_env, expected_return, src, file, errs);
                }
                check_stmts(
                    std::slice::from_ref(&arm.body),
                    &mut arm_env,
                    expected_return,
                    src,
                    file,
                    errs,
                );
                if !stmt_guarantees_return(&arm.body) {
                    branches.push(arm_env);
                }
            }
            merge_flow(env, &branches);
        }
        _ => {}
    }
}

/// Join the states after the bodies. A scalar class or a type of a name that no body assigns stays:
/// a `let` of that name inside of a body is another binding.
fn join(env: &mut Env, flows: &[Env], assigned: &BTreeSet<String>) {
    if !flows.is_empty() {
        merge_flow(env, flows);
    }
    env.classes.classes.retain(|name, class| {
        !assigned.contains(name)
            || flows
                .iter()
                .all(|flow| flow.classes.classes.get(name) == Some(class))
    });
    env.types.retain(|name, ty| {
        !assigned.contains(name) || flows.iter().all(|flow| flow.types.get(name) == Some(ty))
    });
}

/// An `if`, a `match` or a region in the place of a value. A borrowed handle below it that the walk
/// of the statements does not report is refused, as for any other part of an expression.
pub(super) fn check_value(
    node: &Node,
    env: &mut Env,
    expected_return: Option<&TypeAnn>,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    let mut borrowed = false;
    super::super::nerve_walk::for_each_child(node, &mut |child| {
        borrowed |= value_contains_borrow(child, env);
    });
    let before = errs.len();
    check_flow(node, env, expected_return, src, file, errs);
    if borrowed && errs.len() == before {
        report(
            errs,
            src,
            file,
            "borrowed slice handle used outside the supported read/alias/call capability surface"
                .to_string(),
            node.span(),
            SLICE_CAPABILITY_CODE,
        );
    }
}

/// The names of `let (a, b) = value`: each is a new binding with what its part of `value` proves.
pub(super) fn bind_tuple(names: &[String], value: &Node, span: Span, env: &mut Env) {
    let mut value = value;
    while let Node::Paren(inner, _) = value {
        value = inner;
    }
    let written = match value {
        Node::Tuple { elements, .. } if elements.len() == names.len() => Some(elements),
        _ => None,
    };
    let of_value = match expr_type(value, env) {
        Some(TypeAnn::Tuple { elements }) if elements.len() == names.len() => elements,
        _ => Vec::new(),
    };
    // Each part is read before a name is bound: `let (a, b) = (b, a)` reads the outer names.
    let parts: Vec<_> = (0..names.len())
        .map(|at| match written {
            Some(elements) => {
                let part = &elements[at];
                let ty = expr_type(part, env);
                let class = confident_scalar_class(part, &env.classes)
                    .or_else(|| ty.as_ref().and_then(scalar_class_of_ann));
                (expr_kind(part, env), ty, class)
            }
            None => {
                let ty = of_value.get(at).cloned();
                let kind = ty.as_ref().and_then(declared_kind);
                let class = ty.as_ref().and_then(scalar_class_of_ann);
                (kind, ty, class)
            }
        })
        .collect();
    for (at, (name, (kind, ty, class))) in names.iter().zip(parts).enumerate() {
        // One statement binds each name, so the position of the name is part of its identity.
        let binding = (span.start() + at, span.end());
        env.bindings.insert(name.clone(), binding);
        env.of_tuple.insert(binding);
        env.declared.remove(name);
        let borrowed = matches!(kind, Some(HandleKind::Slice { .. }));
        match kind {
            Some(kind) => env.handles.insert(name.clone(), kind),
            None => env.handles.remove(name),
        };
        match ty {
            Some(ty) => env.types.insert(name.clone(), ty),
            None => env.types.remove(name),
        };
        match class {
            Some(class) => env.classes.classes.insert(name.clone(), class),
            None => env.classes.classes.remove(name),
        };
        super::borrow_flow::update_current_flow(env, name, borrowed);
    }
}
