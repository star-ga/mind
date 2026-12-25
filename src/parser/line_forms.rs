// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Forms where a line end, one glued mark or two names made another program than the written
//! one, without a word:
//!
//! * `return` at the end of its line, with the value on the next one;
//! * `1./4.0`, where the point belongs to the element-wise operator and the number is a float;
//! * two `invariant` predicates whose block and name join to one link name.

use super::{P, ParseError, StmtKw, stmt_keyword};
use crate::ast::{Literal, Node, Span, TypeAnn};

impl P<'_> {
    /// Is the cursor at the end of a `return` line of a function with a result, with the value
    /// on a later line? Then the cursor goes to the value.
    ///
    /// Without a result the next line stays a statement of its own, as before.
    pub(super) fn value_below(&mut self) -> bool {
        if !self.at(b'\n') {
            return false;
        }
        let unit = |t: &TypeAnn| match t {
            TypeAnn::Tuple { elements } => elements.is_empty(),
            TypeAnn::Named(name) => name == "unit" || self.names_unit(name),
            _ => false,
        };
        if self.current_fn_ret.as_ref().is_none_or(unit) {
            return false;
        }
        let end_of_line = self.pos;
        self.skip_ws_and_newlines();
        let value = match self.peek() {
            Some(c) if P::is_ident_start(c) => matches!(
                stmt_keyword(self.cur_word()),
                None | Some(StmtKw::If | StmtKw::Region)
            ),
            Some(c) => c.is_ascii_digit() || b"\"'([{-!&~|".contains(&c),
            None => false,
        };
        if !value {
            self.pos = end_of_line;
        }
        value
    }

    /// Does the file write `type name = unit` or `type name = ()`, above or below the cursor?
    fn names_unit(&self, name: &str) -> bool {
        let value = |rest: &str| {
            let rest = rest.strip_prefix(name)?.trim_start().strip_prefix('=')?;
            let rest = rest.trim_start();
            let word = rest.strip_prefix("unit").unwrap_or("_");
            Some(rest.starts_with("()") || !word.bytes().next().is_some_and(P::is_ident_cont))
        };
        let mut aliases = self.src.split("type ").skip(1);
        aliases.any(|rest| value(rest).unwrap_or(false))
    }

    /// The cursor is behind `digits`, which begin at `start`. With a point that is glued to them
    /// and to an operator, and a float literal behind it, they are a float: `1./4.0` is
    /// `1.0 ./ 4.0`. `6./2` stays the element-wise operator on two integers, and a point before
    /// an exponent is refused.
    pub(super) fn beside_a_float(
        &self,
        digits: &str,
        start: usize,
    ) -> Result<Option<Node>, ParseError> {
        match self.b.get(self.pos..) {
            Some([b'.', b'/' | b'*' | b'+' | b'-', right @ ..]) if starts_with_float(right) => {}
            Some([b'.', b'e' | b'E', c, ..]) if c.is_ascii_digit() || b"+-".contains(c) => {
                let message = "a point between a whole number and an exponent is no float: write \
                               the digit, as in `1.0e3`";
                return Err(self.err(message.into()));
            }
            _ => return Ok(None),
        }
        let value = digits
            .parse()
            .map_err(|_| self.err("invalid float".into()))?;
        let span = Span::new(start, self.pos);
        Ok(Some(Node::Lit(Literal::Float(value), span)))
    }

    /// The link name of the predicate `pred` of the invariant block `block`: `block_pred`.
    ///
    /// `a_b.c` and `a.b_c` join to one name; the pair that comes second gets a number. A call
    /// and the declaration ask here, so both get the same name.
    pub(super) fn link_name(&mut self, block: &str, pred: &str) -> String {
        let pair = (block.to_string(), pred.to_string());
        if let Some(name) = self.links.get(&pair) {
            return name.clone();
        }
        let mut name = format!("{block}_{pred}");
        if self.links.values().any(|taken| *taken == name) {
            name = format!("{name}__{}", self.links.len());
        }
        self.links.insert(pair, name.clone());
        name
    }
}

/// Is the first word of `text` a float literal, `4.0` or `4e2`?
fn starts_with_float(text: &[u8]) -> bool {
    let text = text.trim_ascii_start();
    let digit = |c: &u8| c.is_ascii_digit() || *c == b'_';
    let digits = text.iter().take_while(|c| digit(c)).count();
    let tail = &text[digits..];
    text.first().is_some_and(u8::is_ascii_digit)
        && matches!(
            tail,
            [b'.', b'0'..=b'9', ..] | [b'e' | b'E', b'0'..=b'9' | b'+' | b'-', ..]
        )
}
