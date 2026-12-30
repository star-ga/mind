// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value of another type at a place that no line reads: a warning until release 0.11. No value
//! of the program comes out of it. Where a line reads the place, it reads another word or follows
//! a number as an address, so the refusal stays.
//!
//! The place is a variable, a list or a map that gets the value, or a parameter of a function of
//! this module. A branch of a last `if` without `else` gives its function no value: a change of a
//! collection there has no place, where no call may read the function. Every other place counts as
//! read.

use crate::ast::{FnDefData, Literal, Module, Node};
use crate::eval::lower::collection_result::functions as named;
use crate::eval::lower::collection_result::unread_results::{may_be_read, may_drop};
use crate::type_checker::nerve_walk;

use super::super::RefusedKind;
use super::super::facts::{Decls, Env, Fact, fn_key};
use super::super::flows::STORE_METHODS;
use super::super::refusals::LAYOUT_IS_REFUSED;
use super::written;

/// The start and the end of a value in the source.
type At = (usize, usize);

/// The method whose second argument the caller gets back where the map has no such key.
const DEFAULT: &str = "get_or";

/// The name that gets the value; `true`: as a part of a list, a map or another value.
type Holder<'a> = (&'a str, bool);

/// Is `value` the value at `at` (`Some(false)`), or is that one written in it (`Some(true)`)?
fn holds(value: &Node, at: At) -> Option<bool> {
    if (value.span().start(), value.span().end()) == at {
        return Some(false);
    }
    let parts: Vec<&Node> = match value {
        Node::Paren(inner, _) => return holds(inner, at),
        Node::ArrayLit { elements, .. }
        | Node::SetLit { elements, .. }
        | Node::Tuple { elements, .. } => elements.iter().collect(),
        Node::MapLit { entries, .. } => entries.iter().flat_map(|(k, v)| [k, v]).collect(),
        Node::StructLit { fields, .. } => fields.iter().map(|field| &field.value).collect(),
        Node::Call { callee, args, .. } if matches!(callee.as_str(), "Some" | "Ok" | "Err") => {
            args.iter().collect()
        }
        _ => return None,
    };
    let mut parts = parts.into_iter();
    parts.any(|part| holds(part, at).is_some()).then_some(true)
}

fn name_of(node: &Node) -> Option<&str> {
    match written(node) {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        _ => None,
    }
}

/// The list or the map that `node` puts something into, and what it puts there: `v.push(x)` and
/// `vec_push(v, x)`.
fn store(node: &Node) -> Option<(&str, &[Node])> {
    match node {
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } if STORE_METHODS.contains(&method.as_str()) && method != DEFAULT => {
            Some((name_of(receiver)?, args))
        }
        Node::Call { callee, args, .. }
            if matches!(callee.as_str(), "vec_push" | "vec_set" | "map_insert") =>
        {
            let (of, stored) = args.split_first()?;
            Some((name_of(of)?, stored))
        }
        _ => None,
    }
}

/// The name that `node` gives the value at `at`.
fn holder(node: &Node, at: At) -> Option<Holder<'_>> {
    match node {
        Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
            Some((name, holds(value, at)?))
        }
        Node::IndexAssign {
            receiver, value, ..
        } => {
            holds(value, at)?;
            Some((name_of(receiver)?, true))
        }
        node => {
            let (name, stored) = store(node)?;
            let stored = stored.iter().any(|part| holds(part, at).is_some());
            stored.then_some((name, true))
        }
    }
}

/// How often `node` asks nothing but the length of the list `name`, or puts something into it.
fn is_no_read(node: &Node, name: &str) -> bool {
    match node {
        Node::FieldAccess {
            receiver, field, ..
        } => matches!(field.as_str(), "length" | "len") && name_of(receiver) == Some(name),
        Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } if args.is_empty() => {
            matches!(method.as_str(), "length" | "len") && name_of(receiver) == Some(name)
        }
        node => store(node).is_some_and(|(of, _)| of == name),
    }
}

/// Does a line of `body` read the value that `name` holds, or a part of the list `name`?
fn is_read(body: &[Node], (name, part): Holder<'_>) -> bool {
    let (mut reads, mut others) = (0usize, 0usize);
    for stmt in body {
        nerve_walk::walk(stmt, &mut |node| {
            reads += match node {
                Node::Lit(Literal::Ident(read), _) => usize::from(read == name),
                Node::Call { callee, .. } => usize::from(callee == name),
                _ => 0,
            };
            others += usize::from(part && is_no_read(node, name));
        });
    }
    reads > others
}

/// Is `at` an `if` without `else` that ends `last`, or the value of a branch of one? `half`: `last`
/// stands in such a branch.
fn ends_half_an_if(last: Option<&Node>, at: At, half: bool) -> bool {
    let list = |stmts: &[Node], half| ends_half_an_if(stmts.last(), at, half);
    match last {
        None => false,
        Some(Node::Paren(inner, _)) => ends_half_an_if(Some(&**inner), at, half),
        Some(Node::Block { stmts, .. } | Node::Region { body: stmts, .. }) => list(stmts, half),
        Some(Node::If {
            then_branch,
            else_branch,
            span,
            ..
        }) => {
            let half = half || else_branch.is_none();
            half && (span.start(), span.end()) == at
                || list(then_branch, half)
                || else_branch.as_ref().is_some_and(|other| list(other, half))
        }
        Some(Node::Match { arms, .. }) => {
            (arms.iter()).any(|arm| ends_half_an_if(Some(&arm.body), at, half))
        }
        Some(node) => half && holds(node, at) == Some(false),
    }
}

/// Is `fd`, a function of `runs`, called for its changes alone?
fn called_for_a_change(fd: &FnDefData, runs: &[&[Node]]) -> bool {
    let module = Module {
        items: runs.concat(),
        ..Module::default()
    };
    let end = |def: &FnDefData| def.body.last().map(Node::span);
    let mut defs = Vec::new();
    named(&module.items, &mut defs);
    let mut own = defs.iter().filter(|(_, def)| end(def) == end(fd));
    let unread = |(name, _): &(String, &FnDefData)| !may_be_read(&module, name);
    may_drop(fd) && own.next().is_some_and(unread)
}

impl Decls {
    /// Refuse the default `value` of a map whose values are `of` where it is a record of another
    /// layout. 0.10.8 has no such method, so no program loses its value.
    pub(in super::super) fn judge_default(&self, method: &str, of: &Fact, value: &Node, env: &Env) {
        let other = method == DEFAULT && !LAYOUT_IS_REFUSED;
        if !other
            || self
                .other_field_in(of, &self.value_fact(value, env))
                .is_none()
        {
            return;
        }
        let place = (value.span().start(), value.span().end());
        if let Some(found) = self.misplaced.borrow_mut().get_mut(&place) {
            if found.kind == RefusedKind::TypeLater {
                found.kind = RefusedKind::Type;
            }
        }
    }

    /// Make a refusal by the type of a value a warning where no line of `runs`, the statements of
    /// the module, reads the place of the value.
    pub(in super::super) fn settle_unread(&self, runs: &[&[Node]]) {
        let judged = |kind| matches!(kind, RefusedKind::Type | RefusedKind::OtherEnum);
        let mut misplaced = self.misplaced.borrow_mut();
        if LAYOUT_IS_REFUSED || !misplaced.values().any(|found| judged(found.kind)) {
            return;
        }
        let mut functions: Vec<&FnDefData> = Vec::new();
        for item in runs.iter().flat_map(|run| run.iter()) {
            nerve_walk::walk(item, &mut |node| {
                if let Node::FnDef(fd, _) = node {
                    functions.push(fd);
                }
            });
        }
        for (at, found) in misplaced.iter_mut().filter(|(_, r)| judged(r.kind)) {
            let half = |fd: &FnDefData| ends_half_an_if(fd.body.last(), *at, false);
            if functions.iter().any(|fd| {
                self.is_unread(fd, *at, &functions) || half(fd) && called_for_a_change(fd, runs)
            }) {
                found.kind = RefusedKind::TypeLater;
            }
        }
    }

    /// Does `fd` give the value at `at` to a place that nobody reads?
    fn is_unread(&self, fd: &FnDefData, at: At, functions: &[&FnDefData]) -> bool {
        let mut unread = false;
        for stmt in &fd.body {
            nerve_walk::walk(stmt, &mut |node| {
                unread |= match (holder(node, at), node) {
                    (Some(place), _) => !is_read(&fd.body, place),
                    (None, Node::Call { callee, args, .. }) => {
                        let index = args.iter().position(|arg| holds(arg, at) == Some(false));
                        let of = functions
                            .iter()
                            .filter(|fd| fn_key(&fd.name) == fn_key(callee));
                        let mut of = of.zip(index);
                        let (first, second) = (of.next(), of.next());
                        let param = first.filter(|_| second.is_none()).and_then(|(of, index)| {
                            let param = of.params.get(index)?;
                            Some(!is_read(&of.body, (&param.name, false)))
                        });
                        param == Some(true)
                    }
                    _ => false,
                };
            });
        }
        unread
    }
}
