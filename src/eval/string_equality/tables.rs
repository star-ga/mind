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
use super::kinds::{Aside, By, Num};
use super::slots::Contradicted;
use super::{Refused, RefusedKind};
#[cfg(feature = "std-surface")]
use crate::ast::BitOp;
use crate::ast::{BinOp, Literal, Node, Span};
use crate::diagnostics::judged;

/// What is known of a local that holds such an array.
#[derive(Clone, Copy, Debug)]
pub(super) struct Known {
    /// It can hold a number above the largest `i64`.
    high: bool,
    /// Its value was cut to a type of less than 64 bits.
    cut: bool,
    /// The type of its elements: the fact of a sum does not say it.
    of: Option<&'static str>,
}

#[cfg(test)]
thread_local! {
    /// How often a test asked for the type of the elements of a value.
    pub(super) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Is it a value whose declared type is an `array<T>`, a set or a slice?
fn is_list(fact: &Fact) -> bool {
    matches!(fact, Fact::Elems(of, Aside(true)) if **of != Fact::Never)
}

/// Are the two elements integers? A float beside one has other bits.
fn both_whole(of: &[&str; 2]) -> bool {
    of.iter().all(|name| name.starts_with(['i', 'u']))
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
                            self.tables.borrow().contains_key(&at)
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
        // The types behind the tables: that question walks each side to its end, and a sum of numbers
        // asks here for each of its parts again and again.
        if !(self.is_table(left, env) && self.is_table(right, env)) {
            return None;
        }
        let two = self.two_types(node, env);
        let whole = two.is_none_or(|of| both_whole(&of));
        // The result of two types is a `u64` where the left one is, as the build calculates it.
        let of = match two {
            Some(["u64", _]) => Fact::NotStr(Aside((Num::Is("u64"), By::Itself))),
            _ => Fact::NUMBER,
        };
        whole.then(|| Fact::Elems(Box::new(of), Aside(false)))
    }

    /// What an operator on two arrays of numbers is: taken, or refused for its two types.
    pub(super) fn of_arrays(
        &self,
        node: &Node,
        (symbol, span): (&'static str, Span),
        env: &Env,
    ) -> Option<Option<Refused>> {
        let calculates = !matches!(symbol, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let floats = |of: &[&str; 2]| of.iter().all(|name| name.starts_with('f'));
        let table = self.table_result(node, env).is_some();
        let two = self
            .two_types(node, env)
            .filter(|of| calculates && !floats(of));
        let Some(of) = two else {
            return table.then_some(None);
        };
        let what = format!(
            "two types: an array of `{}` and an array of `{}`",
            of[0], of[1]
        );
        let kind = RefusedKind::Operator(symbol, false);
        if !table || self.misreads_high(node, of[0], env) || self.is_cut(node, env) {
            return Some(Some(refused(kind, span, what)));
        }
        let text = super::refusals::message(&refused(kind, span, what));
        let (text, code) = judged(false, text, "E2005");
        Some(Some(refused(RefusedKind::Said(code), span, text)))
    }

    /// Does the build surely read a number above the largest `i64` as one below 0? It divides two arrays
    /// of two types as numbers with a sign, and the result has a sign where the `left` type has one.
    fn misreads_high(&self, node: &Node, left_type: &str, env: &Env) -> bool {
        let (divides, left, right) = match node {
            Node::Paren(inner, _) => return self.misreads_high(inner, left_type, env),
            Node::Binary {
                op, left, right, ..
            } => (matches!(op, BinOp::Div | BinOp::Mod), left, right),
            #[cfg(feature = "std-surface")]
            Node::Bitwise {
                op: BitOp::Or | BitOp::Xor,
                left,
                right,
                ..
            } => (false, left, right),
            _ => return false,
        };
        divides && self.is_high(left, env)
            || (divides || left_type != "u64") && self.is_high(right, env)
    }

    /// Is `node` made of a sum, a difference, a product or a left shift in one type of less than 64
    /// bits? Its result is cut to that type now, and release 0.10.8 calculated on with the whole one.
    fn is_cut(&self, node: &Node, env: &Env) -> bool {
        let (grows, left, right) = match node {
            Node::Paren(inner, _) => return self.is_cut(inner, env),
            Node::Lit(Literal::Ident(name), span) => {
                let site = self.local(name, *span, env).and_then(|bound| bound.site);
                let tables = self.tables.borrow();
                return site.is_some_and(|(at, _)| tables.get(&at).is_some_and(|known| known.cut));
            }
            Node::Binary {
                op, left, right, ..
            } => {
                let grows = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul);
                (grows, left, right)
            }
            #[cfg(feature = "std-surface")]
            Node::Bitwise {
                op, left, right, ..
            } => (matches!(op, BitOp::Shl), left, right),
            _ => return false,
        };
        let narrow = |name: &str| !name.ends_with("64") && !name.ends_with("size");
        let one = grows && self.two_types(node, env).is_none();
        one && self.element_type(left, env).is_some_and(narrow)
            || self.is_cut(left, env)
            || self.is_cut(right, env)
    }

    /// Can the source show such a number in the array `node`? The value of a constant is not at hand.
    fn is_high(&self, node: &Node, env: &Env) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_high(inner, env),
            // A negative word is a literal above `i64::MAX`.
            Node::ArrayLit { elements, .. } => elements
                .iter()
                .any(|part| matches!(part, Node::Lit(Literal::Int(n), _) if *n < 0)),
            Node::Lit(Literal::Ident(name), span) => match self.local(name, *span, env) {
                Some(bound) => bound.site.is_some_and(|(at, _)| {
                    let tables = self.tables.borrow();
                    tables.get(&at).is_some_and(|known| known.high)
                }),
                None => self.element_type(node, env) == Some("u64"),
            },
            Node::Binary { left, right, .. } => self.is_high(left, env) || self.is_high(right, env),
            _ => false,
        }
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
        #[cfg(test)]
        ASKED.with(|asked| asked.set(asked.get() + 1));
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
                    _ => self.known_element(node, env),
                },
                _ => None,
            },
        }
    }

    /// The type that the elements of the first value of the local `node` have.
    fn known_element(&self, node: &Node, env: &Env) -> Option<&'static str> {
        let Node::Lit(Literal::Ident(name), span) = node else {
            return None;
        };
        let (at, _) = self.local(name, *span, env)?.site?;
        self.tables.borrow().get(&at)?.of
    }

    /// The element type of the array `value`: an operator on two types gives 64 bits.
    fn type_made(&self, value: &Node, env: &Env) -> Option<&'static str> {
        match self.two_types(value, env) {
            Some(["u64", _]) => Some("u64"),
            Some(_) => Some("i64"),
            None => self.element_type(value, env),
        }
    }

    /// Note the local `name` when its first value is such an array.
    pub(super) fn note_table(&self, name: &String, value: &Node, env: &Env) {
        if self.is_table(value, env) {
            let of = self.type_made(value, env);
            let (high, cut) = (self.is_high(value, env), self.is_cut(value, env));
            let known = Known { high, cut, of };
            self.tables.borrow_mut().insert(site(name), known);
        }
    }

    /// Record a store of another array into such a local.
    pub(super) fn move_table(&self, name: &str, value: &Node, env: &Env, out: &mut Contradicted) {
        let Some((at, _)) = env.get(name).and_then(|bound| bound.site) else {
            return;
        };
        if !self.is_table(value, env) {
            out.moved.insert(at);
            return;
        }
        // After a value of another type nobody knows which one the name holds.
        let of = self.type_made(value, env);
        if let Some(known) = self.tables.borrow_mut().get_mut(&at) {
            known.of = known.of.filter(|_| known.of == of);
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
