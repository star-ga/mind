// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A cast, a condition or an operator on a value that runs as the address of its parts.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::Stores;
use super::addresses::{is_number, is_word, known};
use super::calls::bare;
use super::kinds::{Kind, kind_of};
use super::types::Ty;
use super::uses::place;
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::diagnostics::judged;
use crate::doc::render_type;
use crate::opt::fold::const_int;
use crate::type_checker::TYPE_ERR_CODE;

const OPERATOR_CODE: &str = "E2005";
const CAST_CODE: &str = "E2016";
const COMPARED_CODE: &str = "E2038";

/// No list has as many bytes: a user address of a 64-bit system has 47 bits.
const LARGEST_LENGTH: i128 = 1 << 47;

/// Is `ty` a `bytes[N]`?
pub(super) fn has_length(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Named(name) if name.starts_with("bytes["))
}

impl Stores<'_> {
    /// Refuse the cast of `expr`, a value of the type `found`, to the number type `to`. A record
    /// and the name of a text give their address as a number of 64 bits.
    pub(super) fn cast_address(&mut self, expr: &Node, found: &Ty, to: &TypeAnn, span: Span) {
        let kind = known(found).and_then(|ty| kind_of(ty, self.fields));
        let Some(kind) = kind.filter(|_| is_number(to)) else {
            return;
        };
        let mut value = expr;
        while let Node::Paren(inner, _) = value {
            value = inner;
        }
        let written = matches!(value, Node::Lit(Literal::Str(_), _));
        let kept = match kind {
            Kind::Text => !written,
            Kind::Record | Kind::Bytes => true,
            _ => false,
        };
        let null = self.captured.uses.null_casts.contains(&place(span));
        if (kept || null) && is_word(to) {
            return;
        }
        let from = known(found).map(render_type).unwrap_or_default();
        let message = format!(
            "a cast of {} to `{}` gives its address, which differs from run to run; {}, or give \
             the place the type `{from}`",
            kind.name(),
            render_type(to),
            kind.number()
        );
        let sure = !is_word(to) || self.captured.leaves.contains(&span.start());
        let (message, code) = judged(sure, message, CAST_CODE);
        self.report(message, span, code);
    }

    /// The condition of an `if`, a `while`, an `assert` or an arm: a text, a list, a map, a set or
    /// `bytes` is no `bool`, and its address is true for each value.
    pub(super) fn condition(&mut self, cond: &Node) -> Ty {
        let found = self.node(cond, None);
        if self.condition_of_map(cond, &found) {
            return found;
        }
        let kind = known(&found).and_then(|ty| kind_of(ty, self.fields));
        let write = match kind {
            Some(Kind::Text) => "`string_len(s) > 0`, or `s != 0` for the null",
            Some(Kind::List | Kind::Map | Kind::Set | Kind::Bytes) => "`v.len() > 0`",
            _ => return found,
        };
        let name = kind.map_or("", Kind::name);
        let message = format!("a condition is a `bool`, and this is {name}: write {write}");
        let (message, code) = judged(false, message, TYPE_ERR_CODE);
        self.report(message, cond.span(), code);
        found
    }

    /// Refuse the operator `symbol` at `span` on `bytes`: it would calculate with the address of the
    /// buffer. A comparison with the null, or with a bound that no length reaches, asks for the
    /// address and stays, and so does the address of a load, as in `__mind_load_i64(b + 8)`.
    pub(super) fn bytes_operand(&mut self, symbol: &str, span: Span, sides: &[(&Node, &Ty)]) {
        let compares = matches!(symbol, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let null = compares
            && sides.iter().any(|(node, _)| {
                let fixed = self.constant(node, 0).map(|constant| constant.number());
                fixed.is_some_and(|n| n == 0 || n >= LARGEST_LENGTH)
            });
        if !compares && sides.len() == 2 && sides.iter().all(|(node, _)| self.is_table(node)) {
            return;
        }
        let is_bytes =
            |ty: &Ty| known(ty).and_then(|ty| kind_of(ty, self.fields)) == Some(Kind::Bytes);
        let bytes = sides.iter().find(|(_, ty)| is_bytes(ty));
        let Some((node, _)) = bytes.filter(|_| !null && self.captured.loaded != Some(span)) else {
            return;
        };
        // One address and a number can be an address again, and `==` can mean one buffer.
        let sure = !compares
            && symbol != "-"
            && sides.len() == 2
            && sides.iter().all(|(_, ty)| is_bytes(ty));
        let message = format!(
            "the operator `{symbol}` does not take `bytes`: it would calculate with the address of \
             the buffer; read the elements, `b[i]`, and calculate with them"
        );
        let (message, code) = judged(sure, message, OPERATOR_CODE);
        self.report(message, node.span(), code);
    }

    /// Is `value` a list of the source, a name of one, or an operator on such values? It holds the
    /// elements, and an operator takes them one by one. A parameter, a constant, a field and
    /// what a call gives hold the address of theirs.
    pub(super) fn is_table(&self, value: &Node) -> bool {
        match bare(value) {
            Node::ArrayLit { .. } => true,
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|name| name.table),
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.is_table(left) && self.is_table(right)
            }
            _ => false,
        }
    }

    /// Only the null 0 and a mark of -1 are the address of no text: `s == 5` is false.
    pub(super) fn text_beside_number(&mut self, op: BinOp, sides: [(&Node, &Ty); 2]) {
        if !matches!(op, BinOp::Eq | BinOp::Ne) {
            return;
        }
        for (text, number) in [(sides[0], sides[1]), (sides[1], sides[0])] {
            let kind = known(text.1).and_then(|ty| kind_of(ty, self.fields));
            let fixed = const_int(number.0).filter(|n| !matches!(n, 0 | -1));
            if let (Some(Kind::Text), Some(n)) = (kind, fixed) {
                let message = format!(
                    "a text is compared with the number {n} here, as an address: write the text, \
                     `\"{n}\"`"
                );
                let (message, code) = judged(false, message, COMPARED_CODE);
                self.report(message, number.0.span(), code);
            }
        }
    }
}
