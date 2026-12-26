// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Arrays of literals. The compiler works out `[4, 5, 6] + [1, 2, 3]` by elements while it builds,
//! also under the name of a constant or of a local. Any other array is an address: the sum of two
//! `array<i64>` parameters added two addresses, and the program ended with a memory fault.
//!
//! A sum of any address is the place of a part in a load, a store or a free:
//! `__mind_load_i64(p + 8)`.

use super::facts::{Decls, Env, Fact, site};
use super::kinds::{Aside, Num};
use super::slots::Contradicted;
use crate::ast::{BinOp, Literal, Node};

/// Is it a value whose declared type is an `array<T>`, a set or a slice?
fn is_list(fact: &Fact) -> bool {
    matches!(fact, Fact::Elems(_, Aside(true)))
}

impl Decls {
    /// Is `node` an array of numbers that is made of literals?
    fn is_table(&self, node: &Node, env: &Env) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_table(inner, env),
            Node::ArrayLit { elements, .. } => {
                let number = |node| self.value_fact(node, env).is_number();
                !elements.is_empty() && elements.iter().all(number)
            }
            Node::Lit(Literal::Ident(name), span) => match self.local(name, *span, env) {
                Some(bound) => {
                    !is_list(&bound.fact)
                        && bound.site.is_some_and(|(at, _)| {
                            self.tables.borrow().contains(&at)
                                && !self.contradicted.moved.contains(&at)
                        })
                }
                None => matches!(self.global_declared(name),
                    Some(Fact::Elems(of, Aside(false))) if of.is_number()),
            },
            _ => self.table_result(node, env).is_some(),
        }
    }

    /// The fact of an arithmetic or a bit operator on two such arrays.
    pub(super) fn table_result(&self, node: &Node, env: &Env) -> Option<Fact> {
        let (left, right) = match node {
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => (left, right),
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, right, .. } => (left, right),
            _ => return None,
        };
        // No operator takes the elements of two types.
        let of = |side| match self.value_fact(side, env) {
            Fact::Elems(of, _) => of.num(),
            _ => Num::Open,
        };
        let apart = || matches!((of(left), of(right)), (Num::Is(a), Num::Is(b)) if a != b);
        let both = self.is_table(left, env) && self.is_table(right, env) && !apart();
        both.then(|| Fact::Elems(Box::new(Fact::NUMBER), Aside(false)))
    }

    /// Note the local `name` when its first value is such an array.
    pub(super) fn note_table(&self, name: &String, value: &Node, env: &Env) {
        if self.is_table(value, env) {
            self.tables.borrow_mut().insert(site(name));
        }
    }

    /// Record a store of another array into such a local.
    pub(super) fn move_table(&self, name: &str, value: &Node, env: &Env, out: &mut Contradicted) {
        if let Some((at, _)) = env
            .get(name)
            .and_then(|bound| bound.site)
            .filter(|_| !self.is_table(value, env))
        {
            out.moved.insert(at);
        }
    }

    /// Note the address that the call `callee(args)` reads, writes or frees: the sum `p + 8` in it
    /// is the place of a part, and no number is made from the record `p`.
    pub(super) fn note_address(&self, callee: &str, args: &[Node]) {
        if takes_address(callee) {
            args.first().into_iter().for_each(|arg| self.mark(arg));
        }
    }

    fn mark(&self, address: &Node) {
        let mut pending = vec![address];
        while let Some(node) = pending.pop() {
            let at = node as *const Node as usize;
            self.addresses.borrow_mut().insert(at);
            pending.extend(address_parts(node));
        }
    }

    pub(super) fn is_address(&self, node: &Node) -> bool {
        let at = node as *const Node as usize;
        self.addresses.borrow().contains(&at)
    }
}

/// Does the intrinsic `callee` take an address first?
fn takes_address(callee: &str) -> bool {
    let takes = ["__mind_load_", "__mind_store_", "__mind_free"];
    takes.iter().any(|name| callee.starts_with(name))
}

/// The parts of `node` that an address is made of when `node` is one.
fn address_parts(node: &Node) -> Vec<&Node> {
    match node {
        Node::Paren(inner, _) | Node::As { expr: inner, .. } => vec![inner],
        Node::Binary {
            op: BinOp::Add | BinOp::Sub,
            left,
            right,
            ..
        } => vec![left, right],
        _ => Vec::new(),
    }
}
