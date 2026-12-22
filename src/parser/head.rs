// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The head of a control form and the bounds of a counting `for` (rows 192 and 212).
//!
//! The grammar (`ForExpression` of `spec/v1.0/grammar-syntax.ebnf`) gives a counting
//! loop two bounds that are each a full expression, and says that in the head of `if`,
//! `while`, `for` and `match` a name before `{` ends the head: the `{` opens the block.
//! A MIND parser replaces this file with the rest of the parser.
//!
//! Each rule here is a `std-surface` form, like `while`: the low-level-only subset
//! (`--no-default-features`) refuses `..=`, a bound of more than one atom and a name before
//! `{ }` in a head, so no text has two meanings in two profiles.

use super::{P, ParseError};
use crate::ast::{Literal, Node};

impl P<'_> {
    /// Parse an expression of a head. A name followed by `{ }` there is not a record literal.
    pub(super) fn head_expr(&mut self) -> Result<Node, ParseError> {
        self.in_head(Self::parse_expr)
    }

    /// A bound of a counting `for`, or its collection: a head expression (row 192), one atom
    /// in the low-level-only subset.
    pub(super) fn bound_expr(&mut self) -> Result<Node, ParseError> {
        if cfg!(feature = "std-surface") {
            self.head_expr()
        } else {
            self.in_head(Self::parse_atom)
        }
    }

    fn in_head(
        &mut self,
        parse: impl FnOnce(&mut Self) -> Result<Node, ParseError>,
    ) -> Result<Node, ParseError> {
        let outer = std::mem::replace(&mut self.head, true);
        let parsed = parse(self);
        self.head = outer;
        parsed
    }

    /// Is the empty `{ }` after a name a record literal? In a head it is the block.
    pub(super) fn empty_brace_is_record(&self) -> bool {
        !self.head || !cfg!(feature = "std-surface")
    }

    /// The low-level-only subset has no head rule: it refuses `Name { }` in a head.
    pub(super) fn refuse_record_in_head(&self) -> Result<(), ParseError> {
        if cfg!(feature = "std-surface") || !self.head || !self.at(b'}') {
            return Ok(());
        }
        Err(self.err(
            "a name before `{ }` in the head of `if`, `for` or `match` needs the `std-surface` \
             feature (a record there is `(Name { })`)"
                .into(),
        ))
    }

    /// Run `f` outside any head: inside `( )` and a block, `Name { }` is a record literal again.
    pub(super) fn ungrouped<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.head, false);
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

    /// The exclusive end of `a..=end`. Exact only for an integer literal end: `a..=b` is
    /// `a..b + 1` except at the largest value, where `b + 1` wraps and the loop would be empty.
    pub(super) fn exclusive_end(&self, end: Node) -> Result<Node, ParseError> {
        let next = match &end {
            Node::Lit(Literal::Int(n), _) => n.checked_add(1),
            Node::Neg { operand, .. } => match **operand {
                Node::Lit(Literal::Int(n), _) => 1i64.checked_sub(n),
                _ => None,
            },
            _ => None,
        };
        let Some(next) = next else {
            return Err(self.err(
                "inclusive range `a..=b` needs an integer literal end here; \
                 write `a..b + 1` for another end (`b + 1` is the same loop unless b is the largest value)"
                    .into(),
            ));
        };
        let span = end.span();
        Ok(match next.checked_neg() {
            Some(magnitude) if next < 0 => Node::Neg {
                operand: Box::new(Node::Lit(Literal::Int(magnitude), span)),
                span,
            },
            _ => Node::Lit(Literal::Int(next), span),
        })
    }
}
