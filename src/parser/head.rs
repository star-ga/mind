// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The head of a control form and the bounds of a counting `for` (rows 192 and 212).
//!
//! The grammar (`ForExpression` of `spec/v1.0/grammar-syntax.ebnf`) gives a counting
//! loop two bounds that are each a full expression, and says that in the head of `if`,
//! `while`, `for` and `match` a name before `{` ends the head: the `{` opens the block. Only
//! where the text behind `Name { }` goes on with what no statement begins with, as in
//! `if Name { }.key() == 7 { … }`, is `Name { }` the record that 0.10 read there. Before a
//! `{` or another operator both readings are possible, so `if Name { } { … }` is refused.
//! A MIND parser replaces this file with the rest of the parser.
//!
//! Each rule here is a `std-surface` form, like `while`: the low-level-only subset
//! (`--no-default-features`) refuses `..=`, a bound of more than one atom and a name before
//! `{ }` in a head, so no text has two meanings in two profiles.

use super::{P, ParseError};
use crate::ast::{Literal, Node, Span};

/// Where an expression stands: a name before `{ }` is a record, or it ends a head.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Head {
    Outside,
    /// The head of `for`, `if` or `while`.
    Block,
    Match,
}

/// Does `next`, the text behind an empty `{ }`, go on with what no statement begins with?
fn goes_on(next: &[u8]) -> bool {
    match next {
        [b'=', b'=', ..] | [b'!', b'=', ..] | [b'&', b'&', ..] | [b'|', b'|', ..] => true,
        [b'a', b's', c, ..] => !(c.is_ascii_alphanumeric() || *c == b'_'),
        [c, ..] => matches!(c, b'.' | b'<' | b'>' | b'+' | b'/' | b'%' | b'^'),
        [] => false,
    }
}

/// The map or set that is an operand of `bound` itself, not of a call in it.
fn literal_operand(bound: &Node) -> Option<Span> {
    match bound {
        Node::MapLit { span, .. } | Node::SetLit { span, .. } => Some(*span),
        Node::Paren(inner, _)
        | Node::As { expr: inner, .. }
        | Node::Neg { operand: inner, .. }
        | Node::BitNot { operand: inner, .. } => literal_operand(inner),
        Node::Binary { left, right, .. } | Node::Logical { left, right, .. } => {
            literal_operand(left).or_else(|| literal_operand(right))
        }
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, right, .. } => {
            literal_operand(left).or_else(|| literal_operand(right))
        }
        _ => None,
    }
}

/// The reader of the head of an `if`: `head_expr`, or `value_head` in value position.
pub(super) type HeadForm<'a> = fn(&mut P<'a>) -> Result<Node, ParseError>;

impl P<'_> {
    /// Parse an expression of a head. A name followed by `{ }` there is not a record literal.
    pub(super) fn head_expr(&mut self) -> Result<Node, ParseError> {
        self.in_head(Head::Block, Self::parse_expr)
    }

    /// The value of a `match`. Arms follow it, so in `Name { } {` the first braces are a record.
    pub(super) fn match_head(&mut self) -> Result<Node, ParseError> {
        self.in_head(Head::Match, Self::parse_expr)
    }

    /// The head of an `if` value. The value gave its atom frame back for its block, so the head is
    /// a level of its own: an `if` in the head of an `if` is one level deeper, like each other form.
    pub(super) fn value_head(&mut self) -> Result<Node, ParseError> {
        self.nest(Self::head_expr)
    }

    /// A bound of a counting `for`, or its collection: a head expression (row 192), one atom
    /// in the low-level-only subset.
    pub(super) fn bound_expr(&mut self) -> Result<Node, ParseError> {
        if cfg!(feature = "std-surface") {
            self.head_expr()
        } else {
            self.in_head(Head::Block, Self::parse_atom)
        }
    }

    /// Refuse a range bound that is a map or a set, or counts with one: the loop would run up to
    /// an address.
    pub(super) fn refuse_literal_bound(&mut self, bound: &Node) -> Result<(), ParseError> {
        let Some(literal) = literal_operand(bound) else {
            return Ok(());
        };
        self.pos = literal.start();
        Err(self.err(
            "a map or a set is no bound of a range: a value stands there without braces".into(),
        ))
    }

    fn in_head(
        &mut self,
        head: Head,
        parse: impl FnOnce(&mut Self) -> Result<Node, ParseError>,
    ) -> Result<Node, ParseError> {
        let outer = std::mem::replace(&mut self.head, head);
        let parsed = parse(self);
        self.head = outer;
        parsed
    }

    /// The text behind the empty `{ }` after a name, in a head. Braces on the next line are the
    /// block, never a record.
    fn behind_empty_braces(&self) -> Option<&[u8]> {
        let blank = |c: &&u8| matches!(c, b' ' | b'\t' | b'\r');
        let name_end = self.b.get(self.pos..)?;
        let blanks = name_end.iter().take_while(blank).count();
        let body = name_end[blanks..].strip_prefix(b"{")?;
        let next = body.trim_ascii_start().strip_prefix(b"}")?;
        let in_head = self.head != Head::Outside && cfg!(feature = "std-surface");
        in_head.then(|| next.trim_ascii_start())
    }

    /// Is the empty `{ }` after a name a record literal? In a head it is the block, if one can be.
    pub(super) fn empty_brace_is_record(&self) -> bool {
        self.behind_empty_braces()
            .is_none_or(|next| goes_on(next) || self.head == Head::Match && next.starts_with(b"{"))
    }

    /// The rule for each name in a head, plain, dotted or a path, that `start` begins and the
    /// cursor is behind: go to the braces of a record, and refuse a text with two readings.
    pub(super) fn name_in_head(&mut self, start: usize) -> Result<(), ParseError> {
        let Some(next) = self.behind_empty_braces() else {
            return Ok(());
        };
        let next = next.first().copied();
        if self.empty_brace_is_record() {
            self.skip_ws();
        } else if let Some(mark @ (b'{' | b'-' | b'&' | b'[' | b'*' | b'|' | b'@')) = next {
            let name = String::from_utf8_lossy(self.b[start..self.pos].trim_ascii_end());
            let message = format!(
                "`{name} {{ }} {}` in a head has two readings: `({name} {{ }})` is a record, \
                 `({name}) {{ }}` is an empty body",
                mark as char
            );
            self.pos = start;
            return Err(self.err(message));
        }
        Ok(())
    }

    /// The low-level-only subset has no head rule: it refuses `Name { }` in a head.
    pub(super) fn refuse_record_in_head(&self) -> Result<(), ParseError> {
        if cfg!(feature = "std-surface") || self.head == Head::Outside || !self.at(b'}') {
            return Ok(());
        }
        Err(self.err(
            "a name before `{ }` in the head of `if`, `for` or `match` needs the `std-surface` \
             feature (a record there is `(Name { })`)"
                .into(),
        ))
    }

    /// An expression inside brackets: the head around them does not reach in.
    pub(super) fn inner_expr(&mut self) -> Result<Node, ParseError> {
        self.ungrouped(Self::parse_expr)
    }

    /// Run `f` outside any head: inside `( )` and a block, `Name { }` is a record literal again.
    pub(super) fn ungrouped<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.head, Head::Outside);
        let result = f(self);
        self.head = outer;
        result
    }

    /// Consume `..` or `..=` at the cursor; `Some(true)` for the inclusive form.
    pub(super) fn range_dots(&mut self) -> Result<Option<bool>, ParseError> {
        let rest = self.b.get(self.pos..).unwrap_or_default();
        let (inclusive, width) = if rest.starts_with(b"..=") {
            if !cfg!(feature = "std-surface") {
                let message = "the inclusive range `..=` needs the `std-surface` feature";
                return Err(self.err(message.into()));
            }
            (true, 3)
        } else if rest.starts_with(b"..") {
            (false, 2)
        } else {
            return Ok(None);
        };
        self.pos += width;
        Ok(Some(inclusive))
    }

    /// The bound of a counting loop and whether it stays inclusive. A literal `a..=b`
    /// is `a..b + 1`. Another end, and the largest value of a width (`b + 1` wraps and
    /// the loop would be empty), stays `b` and is counted by the loop itself.
    pub(super) fn range_end(&self, end: Node, inclusive: bool) -> Result<(Node, bool), ParseError> {
        if !inclusive {
            return Ok((end, false));
        }
        let next = match &end {
            // The word of a literal above `i64::MAX` is negative and stays a word; -1 is
            // `u64::MAX`, which no number follows.
            Node::Lit(Literal::Int(-1), _) => None,
            Node::Lit(Literal::Int(n), span) if *n < 0 => {
                return Ok((Node::Lit(Literal::Int(n + 1), *span), false));
            }
            Node::Lit(Literal::Int(n), _) => n.checked_add(1),
            Node::Neg { operand, .. } => match **operand {
                // Of the negative words only the one of 2^63 has an `i64` with a minus.
                Node::Lit(Literal::Int(n), _) if n >= 0 || n == i64::MIN => {
                    Some(1i64.wrapping_sub(n))
                }
                Node::Lit(Literal::Int(_), _) => {
                    return Err(
                        self.err("an inclusive range ends in a number of no integer type".into())
                    );
                }
                _ => None,
            },
            _ => None,
        };
        let Some(next) = next else {
            return Ok((end, true));
        };
        let span = end.span();
        let next = match next.checked_neg() {
            Some(magnitude) if next < 0 => Node::Neg {
                operand: Box::new(Node::Lit(Literal::Int(magnitude), span)),
                span,
            },
            _ => Node::Lit(Literal::Int(next), span),
        };
        Ok((next, false))
    }
}
