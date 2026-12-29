// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the rewrite of a collection mutator into an assignment does not carry by itself.
//!
//! A bare `m.insert(k, v)` is written `m = m.insert(k, v)` before the lowering. An assignment
//! gives a function no value, so a function that ended with a mutator returned what was left
//! over: an address or a memory fault for the caller that read it. Behind the store of a field,
//! an element or an appended array the place is read back; an insert in a variable is refused,
//! and so is the read of a function whose result is no collection.

use std::collections::BTreeSet;

use crate::ast::{self, Literal, TypeAnn};
use crate::eval::operand_order::assigned::{self, Of};
use crate::eval::operand_order::run_once;
use crate::type_checker::io_calls::is_unit;
use crate::type_checker::lowering_refusals::{COLLECTION_MUTATORS, collection_mutation_as_result};
use crate::type_checker::nerve_walk;

#[path = "collection_reads.rs"]
mod reads;
pub(super) use reads::refuse_reads;
#[cfg(feature = "cross-module-imports")]
pub(crate) use reads::unread_ends;
pub(crate) use reads::{functions, plain_reads, value_reads};

/// The call in a statement in parentheses, when it is a mutator.
pub(super) fn in_parentheses(stmt: &ast::Node) -> Option<&ast::Node> {
    let ast::Node::Paren(inner, _) = stmt else {
        return None;
    };
    match &**inner {
        call if mutator(call).is_some() => Some(call),
        inner => in_parentheses(inner),
    }
}

/// The receiver of a call that has the name of a mutator.
fn mutator(call: &ast::Node) -> Option<&ast::Node> {
    match call {
        ast::Node::MethodCall {
            receiver, method, ..
        } if COLLECTION_MUTATORS.contains(&method.as_str()) => Some(receiver),
        _ => None,
    }
}

/// Is `call` a mutator of an element whose index calls, stores or assigns? Written two times it
/// would run two times: `int_types::rebind` names the array and the index, in this order.
pub(super) fn index_acts(call: &ast::Node) -> bool {
    matches!(mutator(call), Some(ast::Node::IndexAccess { index, .. })
        if run_once::acts(index) || !assigned::in_node(index, Of::VariableOrElement).is_empty())
}

/// `stmt`, a mutator of a collection, as a block of its place: the end of a function knows it.
pub(super) fn in_block(stmt: &mut ast::Node) {
    let span = stmt.span();
    let mut call = std::mem::replace(stmt, ast::Node::Lit(Literal::Int(0), span));
    while let ast::Node::Paren(inner, _) = call {
        call = *inner;
    }
    let span = call.span();
    *stmt = ast::Node::Block {
        stmts: vec![call],
        span,
    };
}

/// Is `value` a mutator of `owner.field`, where `owner` is one name?
pub(super) fn updates_field(owner: &ast::Node, field: &str, value: &ast::Node) -> bool {
    let name = |node: &ast::Node| match node {
        ast::Node::Lit(Literal::Ident(name), _) => Some(name.clone()),
        _ => None,
    };
    let ast::Node::MethodCall {
        receiver, method, ..
    } = value
    else {
        return false;
    };
    matches!(&**receiver, ast::Node::FieldAccess { receiver, field: of, .. }
        if of == field && name(owner).is_some() && name(receiver) == name(owner))
        && COLLECTION_MUTATORS.contains(&method.as_str())
}

/// Give `body` the value of its last statement when that is a mutator and `result`, with its
/// aliases resolved, is a collection. True: `result` is another value, and no line gives one.
/// Without a written result a mutator gives its collection only beside a way that gives one too.
pub(super) fn give(
    body: &mut Vec<ast::Node>,
    result: Option<&TypeAnn>,
    own: &BTreeSet<&str>,
    params: &[ast::Param],
    module: &ast::Module,
) -> bool {
    if result.is_none() && beside_a_value(body, own) && beside_lists(body, own, params, module) {
        end_with_place(body);
        return false;
    }
    match result {
        ty if ty.is_none_or(is_unit) => return false,
        Some(ty)
            if super::is_array_surface_ty(ty)
                || super::is_map_surface_ty(ty)
                || super::is_set_surface_ty(ty) => {}
        Some(ty) => return left_over(body, is_number(ty).then_some(own), true),
        None => return false,
    }
    if let Some(stmt @ ast::Node::Assign { value, .. }) = body.last() {
        if let Some((receiver, method)) = written_back(stmt).filter(|(_, method)| *method != "push")
        {
            collection_mutation_as_result(
                &super::describe_receiver(receiver),
                method,
                value.span(),
            );
            return false;
        }
    }
    end_with_place(body);
    false
}

/// Is `ty` a number or a bool? A handle is none.
fn is_number(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarU32
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "u8" | "u16" | "u32" | "u64" | "usize"
        ),
        _ => false,
    }
}

/// Is the function `name`, whose first parameter is `first`, the method `method` of a record?
/// A method call reaches `type_method` only, never a function named like the method alone.
pub(crate) fn method_of_record(name: &str, first: Option<&TypeAnn>, method: &str) -> bool {
    name.strip_suffix(method)
        .is_some_and(|of| of.ends_with('_'))
        && matches!(first, Some(ty @ TypeAnn::Named(_)) if !is_number(ty))
}

/// The names of the mutators that may be a method of the program: a function of this file, or,
/// with `linked`, of an imported file of the project, is such a method of a record.
pub(super) fn own_mutators(module: &ast::Module, linked: bool) -> BTreeSet<&'static str> {
    let is_own = |method: &str| {
        let fits = |name: &str, first: Option<&TypeAnn>| method_of_record(name, first, method);
        let other = |path: &[String]| path.first().is_none_or(|of| of != "std");
        let declares = |node: &ast::Node| match node {
            ast::Node::FnDef(def, _) => fits(&def.name, def.params.first().map(|p| &p.ty)),
            ast::Node::ExternBlock { fns, .. } => {
                (fns.iter()).any(|f| fits(&f.name, f.params.first().map(|p| &p.ty)))
            }
            ast::Node::Import { path, .. } if linked && other(path) => linked_has(&fits),
            _ => false,
        };
        module
            .items
            .iter()
            .any(|item| nerve_walk::any(item, &declares))
    };
    let names = COLLECTION_MUTATORS.iter().copied();
    names.filter(|method| is_own(method)).collect()
}

/// Has a file of the project that is not of std a function that `fits`? With no table: yes.
#[cfg(not(feature = "cross-module-imports"))]
fn linked_has(_fits: &dyn Fn(&str, Option<&TypeAnn>) -> bool) -> bool {
    true
}

#[cfg(feature = "cross-module-imports")]
fn linked_has(fits: &dyn Fn(&str, Option<&TypeAnn>) -> bool) -> bool {
    crate::project::active_module_table::with(|table| {
        table.is_none_or(|table| {
            let mut all = table.all_exported_fn_refs().into_iter();
            all.any(|(of, f)| !of.starts_with("std.") && fits(&f.name, f.param_types.first()))
        })
    })
}

/// Is what is left over the result of `body`? With `every`: on each way that comes to its end,
/// and no line returns a value. Such a function is refused where it is read. Without `every`: on
/// some way; which one a call takes is not seen, so its read is warned.
fn left_over(body: &[ast::Node], own: Option<&BTreeSet<&str>>, every: bool) -> bool {
    let returns = |n: &ast::Node| matches!(n, ast::Node::Return { value: Some(_), .. });
    stores_at_end(body, own, every)
        && !(every && body.iter().any(|stmt| nerve_walk::any(stmt, &returns)))
}

/// Does `body` end with a mutator, on one of its ways, or with `every` on each? One that was written as an assignment,
/// the block that `in_block` made, which has the span of its call, or a call that is not of
/// `own`: the receiver has no written type, or it stands in a region.
fn stores_at_end(body: &[ast::Node], own: Option<&BTreeSet<&str>>, every: bool) -> bool {
    let is_store = |node: &ast::Node| match node {
        ast::Node::Block { stmts, span } => {
            matches!(&**stmts, [call] if call.span() == *span)
        }
        ast::Node::MethodCall { method, .. } => mutator(node).is_some_and(|of| {
            own.is_some_and(|own| !own.contains(method.as_str()) || new_in(body, of))
        }),
        node => written_back(node).is_some(),
    };
    ends_with(body.last(), &is_store, every)
}

/// Does a read of `def`, which has no written result, get no value on a way that ends with a mutator?
fn open_mutator(def: &ast::FnDefData, own: &BTreeSet<&str>, module: &ast::Module) -> bool {
    beside_a_value(&def.body, own) && !beside_lists(&def.body, own, &def.params, module)
}

/// Does `body`, of a function without a written result, end with a mutator on one way and with a
/// value on another one? A way that ends in a statement without a value is told where the ways are
/// judged (`unit_values::open_ends`).
fn beside_a_value(body: &[ast::Node], own: &BTreeSet<&str>) -> bool {
    use ast::Node as N;
    let ends = |node: &N| match node {
        N::Paren(..) | N::Block { .. } | N::Region { .. } | N::If { .. } | N::Match { .. } => false,
        N::Let { .. } | N::LetTuple { .. } | N::Print { .. } | N::Assert { .. } => false,
        N::While { .. } | N::For { .. } | N::ForEach { .. } => false,
        N::Assign { .. } | N::FieldAssign { .. } | N::IndexAssign { .. } => {
            written_back(node).is_some()
        }
        _ => true,
    };
    ends_with(body.last(), &ends, true)
        && left_over(body, Some(own), false)
        && !left_over(body, Some(own), true)
}

/// Is each other way of `body` the name of a collection, or a call of a function of the file that
/// gives one? No line returns a value then.
fn beside_lists(
    body: &[ast::Node],
    own: &BTreeSet<&str>,
    params: &[ast::Param],
    module: &ast::Module,
) -> bool {
    let surface = |ty: &TypeAnn| {
        super::is_array_surface_ty(ty)
            || super::is_map_surface_ty(ty)
            || super::is_set_surface_ty(ty)
    };
    let bound = |name: &str| {
        let is = |node: &ast::Node| match node {
            ast::Node::Let {
                name: of,
                ann: Some(ty),
                ..
            } => of == name && surface(ty),
            _ => false,
        };
        params.iter().any(|p| p.name == name && surface(&p.ty))
            || body.iter().any(|stmt| nerve_walk::any(stmt, &is))
    };
    let given = |callee: &str| {
        module.items.iter().any(|item| {
            matches!(item, ast::Node::FnDef(def, _)
                if def.name == callee && def.ret_type.as_ref().is_some_and(surface))
        })
    };
    let ends = |node: &ast::Node| match node {
        ast::Node::Lit(Literal::Ident(name), _) => bound(name),
        ast::Node::Call { callee, .. } => given(callee),
        node => stores_at_end(std::slice::from_ref(node), Some(own), true),
    };
    let returns = |n: &ast::Node| matches!(n, ast::Node::Return { value: Some(_), .. });
    ends_with(body.last(), &ends, true) && !body.iter().any(|stmt| nerve_walk::any(stmt, &returns))
}

/// Is `receiver` a variable that `body` binds to a new map or set of the language? It is no
/// record of the program then, whatever methods the program has.
fn new_in(body: &[ast::Node], receiver: &ast::Node) -> bool {
    let ast::Node::Lit(Literal::Ident(of), _) = receiver else {
        return false;
    };
    let bound = body.iter().rev().find_map(|stmt| match stmt {
        ast::Node::Let { name, value, .. } if name == of => Some(&**value),
        _ => None,
    });
    bound.is_some_and(makes_new)
}

/// Is `value` a new map or set of the language?
pub(super) fn makes_new(value: &ast::Node) -> bool {
    matches!(value, ast::Node::Call { callee, .. } if callee == "map_new" || callee == "set_new")
}

/// Is `hit` true of the form that ends `node`, on one of its ways, or with `every` on each?
fn ends_with(node: Option<&ast::Node>, hit: &dyn Fn(&ast::Node) -> bool, every: bool) -> bool {
    let Some(node) = node else {
        return false;
    };
    let end = |node| ends_with(node, hit, every);
    let join = |a: bool, b: bool| if every { a && b } else { a || b };
    hit(node)
        || match node {
            ast::Node::Paren(inner, _) => end(Some(&**inner)),
            ast::Node::Block { stmts, .. } | ast::Node::Region { body: stmts, .. } => {
                end(stmts.last())
            }
            ast::Node::If {
                then_branch,
                else_branch: Some(else_branch),
                ..
            } => join(end(then_branch.last()), end(else_branch.last())),
            ast::Node::Match { arms, .. } => {
                let mut ways = arms.iter().map(|arm| end(Some(&arm.body)));
                if every {
                    !arms.is_empty() && ways.all(|way| way)
                } else {
                    ways.any(|way| way)
                }
            }
            _ => false,
        }
}

/// Read the place back behind a store that ends `body`, also in each branch of its last statement.
fn end_with_place(body: &mut Vec<ast::Node>) {
    let place = body.last().and_then(written_back).map(|of| of.0.clone());
    if place.is_some() {
        body.extend(place);
        return;
    }
    match body.last_mut() {
        Some(ast::Node::Block { stmts, .. }) => end_with_place(stmts),
        Some(ast::Node::If {
            then_branch,
            else_branch: Some(else_branch),
            ..
        }) => {
            end_with_place(then_branch);
            end_with_place(else_branch);
        }
        Some(ast::Node::Match { arms, .. }) => {
            for arm in arms {
                if let ast::Node::Block { stmts, .. } = &mut arm.body {
                    end_with_place(stmts);
                }
            }
        }
        _ => {}
    }
}

/// The receiver and the method of a mutator that was written as an assignment: the form has the
/// place of its call. A written assignment starts before its value.
fn written_back(stmt: &ast::Node) -> Option<(&ast::Node, &str)> {
    let (ast::Node::Assign { value, .. }
    | ast::Node::FieldAssign { value, .. }
    | ast::Node::IndexAssign { value, .. }) = stmt
    else {
        return None;
    };
    match &**value {
        ast::Node::MethodCall {
            receiver, method, ..
        } if stmt.span() == value.span() => Some((receiver, method)),
        _ => None,
    }
}
