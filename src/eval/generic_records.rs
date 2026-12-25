// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record as the argument of a generic function. A record travels as one word, so an
//! instance at a record is sound only when the body moves each value of that type parameter
//! and does nothing else with it: `x`, `Some(x)` or `[x, x]` as the declared result says, or
//! one of them by an `if` over other values. Any other generic function stays refused at a
//! record: an operator there would work on the address.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use super::super::generic_instance::{result_argument, substitute};
use super::super::{mangle_suffix, node_mentions_type_name};
use crate::ast::{FnDefData, Literal, Module, Node, TypeAnn};
use crate::type_checker::nerve_walk::any;

thread_local! {
    /// The records that the module declares.
    static RECORDS: RefCell<BTreeSet<String>> = RefCell::default();
}

/// Read the records of `module`, for the lowering and for its gate.
pub(crate) fn install(module: &Module) {
    RECORDS.with(|records| {
        let mut found = records.borrow_mut();
        found.clear();
        collect(&module.items, &mut found);
    });
}

fn collect(items: &[Node], found: &mut BTreeSet<String>) {
    for item in items {
        match item {
            Node::StructDef { name, .. } => {
                found.insert(name.clone());
            }
            Node::Block { stmts, .. } => collect(stmts, found),
            _ => {}
        }
    }
}

fn is_record(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Named(name) if RECORDS.with(|records| records.borrow().contains(name)))
}

/// Is `ty` a type that an instance can be made at: a scalar or a record of the module?
pub(crate) fn concrete(ty: &TypeAnn) -> bool {
    mangle_suffix(ty).is_some() || is_record(ty)
}

/// Has the generic function `fd` an instance with the type `ty` for its type parameter `tp`?
pub(crate) fn takes(fd: &FnDefData, tp: &str, ty: &TypeAnn) -> bool {
    mangle_suffix(ty).is_some() || is_record(ty) && only_moves(fd, tp)
}

/// Does `fd` only move its values of type `tp`?
fn only_moves(fd: &FnDefData, tp: &str) -> bool {
    let of_tp = |ty: &TypeAnn| matches!(ty, TypeAnn::Named(n) if n == tp);
    let names_tp =
        |ty: &TypeAnn| substitute(ty, &|name| (name == tp).then_some(TypeAnn::ScalarI64)) != *ty;
    let params = || fd.params.iter();
    if params().any(|p| !of_tp(&p.ty) && names_tp(&p.ty))
        || fd.body.iter().any(|node| node_mentions_type_name(node, tp))
    {
        return false;
    }
    let of_params: Vec<&str> = params()
        .filter(|p| of_tp(&p.ty))
        .map(|p| p.name.as_str())
        .collect();
    let is_param = |node: &Node| matches!(node, Node::Lit(Literal::Ident(n), _) if of_params.contains(&n.as_str()));
    match (&fd.ret_type, &fd.body[..]) {
        (Some(ret), [body]) => moves(body, ret, &of_tp, &is_param),
        _ => false,
    }
}

/// Is `body` a parameter of the type in the shape that the result `ret` declares, and no more?
fn moves(
    body: &Node,
    ret: &TypeAnn,
    of_tp: &dyn Fn(&TypeAnn) -> bool,
    is_param: &dyn Fn(&Node) -> bool,
) -> bool {
    let value = match body {
        Node::Return { value: Some(v), .. } => v.as_ref(),
        other => other,
    };
    match (ret, value) {
        (
            ty,
            Node::If {
                cond,
                then_branch,
                else_branch: Some(other),
                ..
            },
        ) if of_tp(ty) => {
            let one = |branch: &[Node]| match branch {
                [value] => moves(value, ret, of_tp, is_param),
                _ => false,
            };
            !any(cond, &|node| is_param(node)) && one(then_branch) && one(other)
        }
        (ty, value) if of_tp(ty) => is_param(value),
        (
            TypeAnn::Generic { name, args },
            Node::Call {
                callee,
                args: given,
                ..
            },
        ) => {
            name == "Option"
                && callee == "Some"
                && matches!(&args[..], [ty] if of_tp(ty))
                && matches!(&given[..], [value] if is_param(value))
        }
        (TypeAnn::Array { element, length }, Node::ArrayLit { elements, .. }) => {
            of_tp(element) && elements.len() == *length as usize && elements.iter().all(is_param)
        }
        _ => false,
    }
}

/// The record that the argument `value` is, where its own text or its scope says it.
pub(crate) fn record_of(
    value: &Node,
    scope: &HashMap<String, TypeAnn>,
    fn_returns: &HashMap<String, TypeAnn>,
) -> Option<TypeAnn> {
    let found = match value {
        Node::StructLit { name, .. } => Some(TypeAnn::Named(name.clone())),
        Node::Lit(Literal::Ident(name), _) => scope.get(name).cloned(),
        Node::Call { callee, args, .. } => {
            let ret = fn_returns.get(callee)?;
            match result_argument(ret) {
                Some(at) => record_of(args.get(at)?, scope, fn_returns),
                None => Some(ret.clone()),
            }
        }
        Node::Paren(inner, _) => record_of(inner, scope, fn_returns),
        _ => None,
    };
    found.filter(is_record)
}

/// The part of the symbol of an instance that `ty` gives; `None` for a type that is not concrete.
pub(crate) fn suffix(ty: &TypeAnn) -> Option<String> {
    match (mangle_suffix(ty), ty) {
        (Some(scalar), _) => Some(scalar.to_string()),
        (None, TypeAnn::Named(name)) if is_record(ty) => Some(name.clone()),
        _ => None,
    }
}
