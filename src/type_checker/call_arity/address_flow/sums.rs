// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Arithmetic on a number and a text, and the elements that keep the result. `s + 8` is the
//! address of a part of the record; arithmetic on it is never refused, and what it gives is made
//! from an address. The difference of two such values is a number, and so is `p % 8`, which asks
//! how an address is aligned: the same in each run. An alignment that is not surely the same in
//! each run (`p % 16`, `p / 8 * 8`) is a warning where it leaves, never E2001.

use super::Flow;
use super::facts::{self, name_of};
use super::values::{NEG, SUM, Val};
use crate::ast::{BinOp, Literal, Node};

impl<'a> Flow<'a> {
    pub(super) fn binary(&mut self, op: &BinOp, left: &'a Node, right: &'a Node) -> Val<'a> {
        let (l, r) = (self.expr(left), self.expr(right));
        match op {
            BinOp::Mod if matches!(self.written_int(right), Some(1 | 2 | 4 | 8)) => Val::Other,
            // A record of the heap starts at a multiple of 16, the record of a text literal and
            // a block of an arena only at one of 8: this remainder is not surely the same.
            BinOp::Mod if self.written_int(right) == Some(16) => l.product(&r).doubtful(),
            BinOp::Mul if self.rounds(left, right) => l.product(&r).doubtful(),
            BinOp::Mul | BinOp::Div | BinOp::Mod => l.product(&r),
            BinOp::Add => match (l.record_at(), r.record_at()) {
                (None, Some(at)) if l.may_be_number() => Val::Summed(Some(at)),
                (Some(at), None) if r.may_be_number() => Val::Summed(Some(at)),
                _ => l.plus(r),
            },
            BinOp::Sub => match r.text_at() {
                // A text taken from a written number leaves nothing to use.
                Some(at) if matches!(l, Val::Plain | Val::Literal(_)) => {
                    let what = if literal(left) == Some(0) { NEG } else { SUM };
                    Val::Address(at, what)
                }
                // A number taken from an address leaves an address; the difference of two addresses
                // is a number.
                _ if facts::is_number(left) || matches!(r, Val::Plain | Val::Literal(_)) => {
                    l.plus(r)
                }
                _ => Val::Other,
            },
            _ => Val::Other,
        }
    }

    /// Is `left * right` of the form `x / n * n` with a written alignment `n`?
    fn rounds(&mut self, mut left: &'a Node, right: &'a Node) -> bool {
        while let Node::Paren(inner, _) = left {
            left = inner;
        }
        let Node::Binary {
            op: BinOp::Div,
            right: by,
            ..
        } = left
        else {
            return false;
        };
        let n = self.written_int(right);
        matches!(n, Some(1 | 2 | 4 | 8 | 16)) && self.written_int(by) == n
    }

    /// The number that the source writes at `node`, also by the name of a constant or a binding.
    pub(super) fn written_int(&mut self, node: &Node) -> Option<i64> {
        let Some(name) = name_of(node) else {
            return literal(node);
        };
        match self.names.get(name) {
            Some(slot) => slot.written,
            None => self.widths.get(name).copied(),
        }
    }

    pub(super) fn store_element(&mut self, receiver: &'a Node, index: &'a Node, value: &'a Node) {
        for part in [receiver, index] {
            let val = self.expr(part);
            self.used(&val);
        }
        let val = self.expr(value);
        if let Some(name) = name_of(receiver) {
            self.mark((name, literal(index)), &val);
        }
        self.used(&val);
    }

    /// `element` gets `val`; an index that is not written is `None`.
    pub(super) fn mark(&mut self, element: (&'a str, Option<i64>), val: &Val<'a>) {
        match val {
            Val::Address(at, SUM | NEG) | Val::Summed(Some(at)) => {
                self.texted.insert(element, (*at, true));
            }
            Val::Maybe(at) => {
                self.texted.insert(element, (*at, false));
            }
            // This way passes here, so the element holds the new value.
            _ if element.1.is_some() => {
                self.texted.remove(&element);
            }
            _ => {}
        }
    }

    /// The value of an element of `receiver`.
    pub(super) fn element(&mut self, receiver: &'a Node, index: &'a Node) -> Val<'a> {
        for part in [receiver, index] {
            let val = self.expr(part);
            self.used(&val);
        }
        let index = literal(index);
        let Some(name) = name_of(receiver) else {
            return Val::Other;
        };
        let exact = index.and_then(|at| self.texted.get(&(name, Some(at))));
        if let Some((at, true)) = exact {
            return Val::Address(*at, SUM);
        }
        let may = |of: Option<i64>| index.is_none() || of.is_none() || of == index;
        let mut marks = self.texted.iter();
        let found = marks.find(|((array, of), _)| *array == name && may(*of));
        found.map_or(Val::Other, |(_, (at, _))| Val::Maybe(*at))
    }

    /// Another value takes the name: its elements are not the ones that were marked.
    pub(super) fn forget(&mut self, name: &str) {
        self.texted.retain(|(array, _), _| *array != name);
    }
}

/// The integer that the source writes at `node`.
pub(super) fn literal(node: &Node) -> Option<i64> {
    match node {
        Node::Paren(inner, _) => literal(inner),
        Node::Lit(Literal::Int(n), _) => Some(*n),
        _ => None,
    }
}
