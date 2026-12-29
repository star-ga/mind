// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The constants of a text: a number, or a list of i64, f64 or String. Those of a program are
//! checked each. One of a std text is a name for the bodies of its own module, when it has a value
//! that a program may give one and no other std text declares the name: the compiler has one table
//! of names for std. Each other one stays without a type, so a body that reads it is refused.

use super::admit::constant;
use super::records::TEXT;
use super::types::{Callees, Check, Ty, equal, reject};
use super::{arrays, names};
use crate::ast::{Module, Node};
use std::collections::BTreeMap;

/// The names that a body sees before its parameters.
pub(super) type Globals = BTreeMap<String, Ty>;

fn bind(node: &Node, callees: Callees, globals: &mut Globals) -> Check<()> {
    let Node::Const {
        name,
        ty,
        value,
        attrs,
        ..
    } = node
    else {
        return Ok(());
    };
    if !attrs.is_empty() {
        return reject("lane.source.const_attributes");
    }
    if let Node::ArrayLit { elements, .. } = value.as_ref() {
        return arrays::bind_const(name, ty.as_ref(), elements, globals);
    }
    let actual = constant(value, callees, globals)?;
    if let Some(ty) = ty {
        equal(actual, names::scalar_named(ty, callees.records)?)?;
    }
    if !matches!(actual, Ty::I64 | Ty::F64 | Ty::Record(TEXT))
        || globals.insert(name.clone(), actual).is_some()
    {
        return reject("lane.source.const_type");
    }
    Ok(())
}

pub(super) fn of_program(items: &[Node], callees: Callees) -> Check<Globals> {
    let mut globals = Globals::new();
    for node in items {
        bind(node, callees, &mut globals).map_err(|r| r.located(node.span().start()))?;
    }
    Ok(globals)
}

fn declares(module: &Module, wanted: &str) -> usize {
    let same = |n: &&Node| matches!(n, Node::Const { name, .. } if name == wanted);
    module.items.iter().filter(same).count()
}

/// The constants of the std text `at` of `modules`, and their declarations in its order.
pub(super) fn of_std<'s>(
    modules: &[&'s Module],
    at: usize,
    callees: Callees,
) -> (Globals, Vec<&'s Node>) {
    let mut globals = Globals::new();
    let mut nodes = Vec::new();
    let own: &'s Module = modules[at];
    for node in &own.items {
        let Node::Const { name, .. } = node else {
            continue;
        };
        let alone = modules.iter().map(|m| declares(m, name)).sum::<usize>() == 1;
        let mut more = globals.clone();
        if alone && bind(node, callees, &mut more).is_ok() {
            globals = more;
            nodes.push(node);
        }
    }
    (globals, nodes)
}
