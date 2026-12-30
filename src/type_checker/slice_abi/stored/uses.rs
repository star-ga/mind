// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the body of a function does with a name that can hold an address.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, BTreeSet};

use super::super::call_signature;
use super::types::{integer, is_float, is_raw};
use crate::ast::{BinOp, FnDefData, Literal, Node, Span, TypeAnn};
use crate::opt::fold::const_int;
use crate::type_checker::nerve_walk::{for_each_child, straight, walk};

type Place = (usize, usize);

pub(super) fn place(span: Span) -> Place {
    (span.start(), span.end())
}

#[derive(Default)]
pub(super) struct Uses {
    /// The names whose memory a store fills, or a function that gets the new memory.
    pub(super) filled: BTreeSet<String>,
    /// The names whose value the program follows: a method, an index, a loop, an argument.
    pub(super) followed: BTreeSet<String>,
    /// The first values of the names that the straight line of the body surely follows.
    pub(super) follows: BTreeSet<Place>,
    /// How often a name is an argument, and the names whose parts the body can change.
    pub(super) given: BTreeMap<String, usize>,
    pub(super) changed: BTreeSet<String>,
    /// The first value of each `let`.
    pub(super) lets: BTreeSet<Place>,
    /// The values that a `let` writes for a name that no line reads, and their written parts.
    pub(super) unread: BTreeSet<Place>,
    /// Those of a name that only loads of the machine read: it holds an address on purpose.
    pub(super) loaded: BTreeSet<Place>,
    /// The casts that are compared with the null: `v as i64 == 0`.
    pub(super) null_casts: BTreeSet<Place>,
}

/// The name at the start of an address, `p` of `p` and of `p + 8`.
fn base(node: &Node) -> Option<&str> {
    match node {
        Node::Paren(inner, _) => base(inner),
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Binary {
            op: BinOp::Add,
            left,
            ..
        } => base(left),
        _ => None,
    }
}

fn is_number(ty: &TypeAnn) -> bool {
    integer(ty).is_some() || is_float(ty) || *ty == TypeAnn::ScalarBool
}

impl Uses {
    pub(super) fn of(body: &[Node]) -> Self {
        let mut uses = Uses::default();
        let mut raw = BTreeSet::new();
        // How often a name is read, and how often as the address of a load.
        let mut reads: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
        let mut lets = Vec::new();
        let mut values: Vec<(&str, &Node)> = Vec::new();
        for stmt in body {
            walk(stmt, &mut |node| match node {
                Node::Let { name, value, .. } => {
                    if is_raw(value) {
                        raw.insert(name.as_str());
                    }
                    lets.push((name.as_str(), place(value.span())));
                    lets.push((name.as_str(), place(plain(value).span())));
                    values.push((name.as_str(), &**value));
                }
                Node::Lit(Literal::Ident(name), _) => reads.entry(name).or_default().0 += 1,
                Node::Call { callee, args, span } => {
                    uses.call(callee, args, *span, &raw);
                    let from = args.first().and_then(base);
                    if let Some(name) = from.filter(|_| callee.starts_with("__mind_load_")) {
                        reads.entry(name).or_default().1 += 1;
                    }
                }
                Node::IndexAssign { receiver: of, .. } | Node::Ref { inner: of, .. } => {
                    uses.changes(of);
                }
                Node::MethodCall {
                    receiver: of,
                    method,
                    ..
                } => {
                    uses.follow(of);
                    if !matches!(method.as_str(), "len" | "length" | "get") {
                        uses.changes(of);
                    }
                }
                Node::IndexAccess { receiver: of, .. } | Node::ForEach { collection: of, .. } => {
                    uses.follow(of)
                }
                Node::Binary {
                    op: BinOp::Eq | BinOp::Ne,
                    left,
                    right,
                    ..
                } => {
                    for (cast, null) in [(left, right), (right, left)] {
                        if const_int(null) == Some(0) {
                            uses.null_casts.insert(place(plain(cast).span()));
                        }
                    }
                }
                _ => {}
            });
        }
        for (_, value) in values.iter().filter(|(name, _)| !reads.contains_key(name)) {
            parts(value, &mut |part| {
                uses.unread.insert(place(part.span()));
            });
        }
        let surely = surely_followed(body);
        for (name, value) in lets {
            uses.lets.insert(value);
            if surely.contains(name) {
                uses.follows.insert(value);
            }
            if reads.get(name).is_some_and(|(all, loads)| all == loads) {
                uses.loaded.insert(value);
            }
        }
        uses
    }

    fn changes(&mut self, node: &Node) {
        if let Node::Lit(Literal::Ident(name), _) = plain(node) {
            self.changed.insert(name.clone());
        }
    }

    fn follow(&mut self, node: &Node) {
        if let Node::Lit(Literal::Ident(name), _) = plain(node) {
            self.followed.insert(name.clone());
        }
    }

    fn call(&mut self, callee: &str, args: &[Node], span: Span, raw: &BTreeSet<&str>) {
        let stores = callee.starts_with("__mind_store_");
        let params = call_signature(callee, span).map_or(Vec::new(), |found| found.0);
        for (at, arg) in args.iter().enumerate() {
            self.follow(arg);
            if let Node::Lit(Literal::Ident(name), _) = plain(arg) {
                *self.given.entry(name.clone()).or_default() += 1;
            }
            let Some(name) = base(arg) else {
                continue;
            };
            let handed = raw.contains(name) && params.get(at).is_some_and(is_number);
            if stores && at == 0 || handed {
                self.filled.insert(name.to_string());
            }
        }
    }
}

pub(super) fn plain(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => plain(inner),
        node => node,
    }
}

/// Give `out` the value `node` and each part of it that is written out here.
fn parts<'a>(node: &'a Node, out: &mut impl FnMut(&'a Node)) {
    out(node);
    match node {
        Node::Paren(inner, _) => parts(inner, out),
        Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
            elements.iter().for_each(|part| parts(part, out));
        }
        Node::StructLit { fields, .. } => {
            fields.iter().for_each(|field| parts(&field.value, out));
        }
        Node::Call { callee, args, .. } if matches!(callee.as_str(), "Some" | "Ok" | "Err") => {
            args.iter().for_each(|part| parts(part, out));
        }
        _ => {}
    }
}

/// The names whose value the straight line of `body` reads as an address: with a method, an index,
/// a loop, a `match` or a function that takes a text or a list.
fn surely_followed(body: &[Node]) -> BTreeSet<&str> {
    fn visit<'a>(node: &'a Node, out: &mut BTreeSet<&'a str>) {
        let mut follow = |of: &'a Node| {
            if let Node::Lit(Literal::Ident(name), _) = plain(of) {
                out.insert(name);
            }
        };
        match node {
            Node::MethodCall { receiver: of, .. }
            | Node::IndexAccess { receiver: of, .. }
            | Node::FieldAccess { receiver: of, .. } => follow(of),
            Node::Call { callee, args, .. }
                if callee.starts_with("string_") || callee.starts_with("vec_") =>
            {
                args.iter().take(1).for_each(follow);
            }
            Node::ForEach { collection, .. } => {
                follow(collection);
                return visit(collection, out);
            }
            Node::Match { scrutinee, .. } => {
                follow(scrutinee);
                return visit(scrutinee, out);
            }
            Node::If { cond, .. } => return visit(cond, out),
            Node::While { .. } | Node::For { .. } | Node::Logical { .. } => return,
            Node::Closure(..) | Node::FnDef(..) => return,
            _ => {}
        }
        for_each_child(node, &mut |child| visit(child, out));
    }
    let mut out = BTreeSet::new();
    straight(body).iter().for_each(|stmt| visit(stmt, &mut out));
    out
}

/// The functions of `items` that give the address of memory which they fill themselves.
pub(super) fn builders(items: &[Node], out: &mut BTreeSet<String>) {
    let gives = |fd: &FnDefData| {
        let last = fd.body.last().and_then(|last| match last {
            Node::Return { value, .. } => value.as_deref(),
            last => Some(last),
        });
        let name = last.and_then(base);
        name.is_some_and(|name| Uses::of(&fd.body).filled.contains(name))
    };
    for item in items {
        match item {
            Node::FnDef(fd, _) if gives(fd) => drop(out.insert(fd.name.clone())),
            Node::Block { stmts, .. } => builders(stmts, out),
            _ => {}
        }
    }
}
