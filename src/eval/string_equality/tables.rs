// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Arrays of literals. The compiler works out `[4, 5, 6] + [1, 2, 3]` by elements while it builds,
//! also under the name of a constant or of a local. Any other array is an address: the sum of two
//! `array<i64>` parameters added two addresses, and the program ended with a memory fault.
//!
//! A sum of any address is the place of a part in a load, a store or a free:
//! `__mind_load_i64(p + 8)`.

use super::borders::refused;
use super::facts::{Decls, Env, Fact, site};
use super::kinds::{Aside, Num};
use super::slots::Contradicted;
use super::{Refused, RefusedKind};
#[cfg(feature = "std-surface")]
use crate::ast::BitOp;
use crate::ast::{BinOp, Literal, Node, Span};

/// Is it a value whose declared type is an `array<T>`, a set or a slice?
fn is_list(fact: &Fact) -> bool {
    matches!(fact, Fact::Elems(of, Aside(true)) if **of != Fact::Never)
}

impl Decls {
    /// Is `node` an array of numbers that is made of literals?
    pub(super) fn is_table(&self, node: &Node, env: &Env) -> bool {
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
        let both = self.is_table(left, env) && self.is_table(right, env);
        let both = both && self.two_types(node, env).is_none();
        both.then(|| Fact::Elems(Box::new(Fact::NUMBER), Aside(false)))
    }

    /// What an operator on two arrays of numbers is: taken, or refused for its two types.
    pub(super) fn of_arrays(
        &self,
        node: &Node,
        (symbol, span): (&'static str, Span),
        env: &Env,
    ) -> Option<Option<Refused>> {
        if self.table_result(node, env).is_some() {
            return Some(None);
        }
        let calculates = !matches!(symbol, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let floats = |of: &[&str; 2]| of.iter().all(|name| name.starts_with('f'));
        let two = self
            .two_types(node, env)
            .filter(|of| calculates && !floats(of));
        two.map(|[a, b]| {
            let what = format!("two types: an array of `{a}` and an array of `{b}`");
            Some(refused(RefusedKind::Operator(symbol, false), span, what))
        })
    }

    /// The two element types of an operator on two arrays: no operator takes them. The count of a
    /// shift has a type of its own.
    pub(super) fn two_types(&self, node: &Node, env: &Env) -> Option<[&'static str; 2]> {
        let [left, right] = match node {
            Node::Binary { left, right, .. } => [left, right],
            #[cfg(feature = "std-surface")]
            Node::Bitwise {
                op, left, right, ..
            } if !matches!(op, BitOp::Shl | BitOp::Shr) => [left, right],
            _ => return None,
        };
        match [left, right].map(|side| self.element_type(side, env)) {
            [Some(a), Some(b)] if a != b => Some([a, b]),
            _ => None,
        }
    }

    /// The written type of the elements of the array `node`.
    fn element_type(&self, node: &Node, env: &Env) -> Option<&'static str> {
        match node {
            Node::Paren(inner, _) => self.element_type(inner, env),
            Node::Binary { left, right, .. } => {
                let of = self.element_type(left, env);
                of.or_else(|| self.element_type(right, env))
            }
            #[cfg(feature = "std-surface")]
            Node::Bitwise {
                op, left, right, ..
            } => {
                let shift = matches!(op, BitOp::Shl | BitOp::Shr);
                let of = self.element_type(left, env);
                of.or_else(|| self.element_type(right, env).filter(|_| !shift))
            }
            _ => match self.value_fact(node, env) {
                Fact::Elems(of, _) => match of.num() {
                    Num::Is(name) => Some(name),
                    _ => None,
                },
                _ => None,
            },
        }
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
