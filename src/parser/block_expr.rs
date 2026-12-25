// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `{` in expression position: a map or set literal, or a block (row 193).
//!
//! The literal is read first: the map `{ k: v }`, the set `{ a, b }`, and `{ a }`. A block is
//! what no literal can be: braces with a statement, as in `{ let t = 1; t + 1 }`, whose tail
//! expression is its value. The grammar (`BlockExpression` of `spec/v1.0/grammar-syntax.ebnf`)
//! reads `{ a }` as a block too: `unit_variants/one_element.rs` decides that by the place.
//! An offset where the literal failed is kept: a nest of braces costs its length per level.
//! A MIND parser replaces this file with the rest of the parser.
//!
//! The block is a `std-surface` form, like `while`: the low-level-only subset
//! (`--no-default-features`) refuses it by name, so no text has two meanings in two profiles.

use super::limits::PARSE_DEPTH_EXCEEDED;
use super::{P, ParseError};
use crate::ast::{Node, Span};

impl P<'_> {
    /// Read the statements after a `{` that was just read, up to its `}`, and record the brace
    /// when `;` stands after the last one: the tree does not keep that `;`.
    pub(super) fn fn_body_stmts(&mut self) -> Result<Vec<Node>, ParseError> {
        let open = self.pos.saturating_sub(1);
        let mut stmts = Vec::new();
        let mut semicolon = false;
        self.skip_ws_and_newlines();
        while !self.at_end() && !self.at(b'}') {
            self.parse_stmt_into(&mut stmts)?;
            semicolon = false;
            self.skip_ws();
            while let Some(b';' | b'\n') = self.peek() {
                semicolon |= self.at(b';');
                self.pos += 1;
                self.skip_ws();
            }
        }
        if semicolon && cfg!(feature = "std-surface") {
            let brace = Span::new(open, self.pos + 1);
            self.spelling.semicolon_braces.push(brace);
        }
        Ok(stmts)
    }

    /// Does the operator at the cursor, on a line after `left`, begin the next statement? A
    /// `match` or a brace form that is a statement ends at its `}`, as an `if` does, so `-a` and
    /// `&a` on the next line are values of their own. No value begins with another operator.
    pub(super) fn begins_statement(&self, left: &Node) -> bool {
        let braces = match left {
            Node::Match { .. }
            | Node::Block { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. }
            | Node::If { .. } => true,
            #[cfg(feature = "std-surface")]
            Node::Region { .. } => true,
            _ => false,
        };
        braces
            && left.span_start() == self.statement
            && (self.at(b'-') || self.at(b'&') && self.b.get(self.pos + 1) != Some(&b'&'))
    }

    /// Parse the `{` at the cursor in expression position.
    pub(super) fn parse_brace_expr(&mut self) -> Result<Node, ParseError> {
        let start = self.pos;
        if !self.form_failed.contains(&start) {
            if let Some(literal) = self.ungrouped(Self::parse_map_lit)? {
                return Ok(literal);
            }
            self.form_failed.insert(start);
            self.pos = start;
        }
        self.nest(|p| p.expect(b'{'))?;
        let stmts = self.parse_fn_body_stmts()?;
        self.skip_ws_and_newlines();
        self.expect(b'}')?;
        let span = Span::new(start, self.pos);
        if !cfg!(feature = "std-surface") {
            self.pos = start;
            return Err(
                self.err("a block in expression position needs the `std-surface` feature".into())
            );
        }
        Ok(Node::Block { stmts, span })
    }

    /// Parse a brace literal: a MAP `{ key: value, … }` (colon-separated) or a
    /// SET `{ a, b, c }` (comma-separated, no colons). Disambiguated by the
    /// token after the first element: `:` → map, `,`/`}` → set. The empty `{}`
    /// is a MapLit (both lower to `map_new`). Trailing comma allowed.
    /// `None`: the first element is no expression, or none of the three tokens follows it.
    fn parse_map_lit(&mut self) -> Result<Option<Node>, ParseError> {
        let start = self.pos;
        self.expect(b'{')?;
        self.skip_ws_and_newlines();
        if self.at(b'}') {
            self.pos += 1;
            return Ok(Some(Node::MapLit {
                entries: Vec::new(),
                span: Span::new(start, self.pos),
            }));
        }
        // Parse the first element, then decide map vs set by the next token.
        // It may be the first statement of a block: then an operator on the next line is no part.
        let outer = std::mem::replace(&mut self.statement, self.pos);
        let first = self.parse_expr();
        self.statement = outer;
        let first = match first {
            Err(e) if e.cause_code == Some(PARSE_DEPTH_EXCEEDED) => return Err(e),
            Err(_) => return Ok(None),
            Ok(first) => first,
        };
        self.skip_ws();
        if self.at(b':') {
            // MAP: `{ k: v, … }`.
            self.pos += 1; // ':'
            self.skip_ws_and_newlines();
            let first_val = self.parse_expr()?;
            let mut entries: Vec<(Node, Node)> = vec![(first, first_val)];
            self.skip_ws_and_newlines();
            while self.eat(b',') {
                self.skip_ws_and_newlines();
                if self.at(b'}') {
                    break;
                }
                let key = self.parse_expr()?;
                self.skip_ws();
                self.expect(b':')?;
                self.skip_ws_and_newlines();
                let value = self.parse_expr()?;
                entries.push((key, value));
                self.skip_ws_and_newlines();
            }
            self.skip_ws_and_newlines();
            self.expect(b'}')?;
            return Ok(Some(Node::MapLit {
                entries,
                span: Span::new(start, self.pos),
            }));
        }
        // SET: `{ a, b, c }`.
        let mut elements: Vec<Node> = vec![first];
        self.skip_ws_and_newlines();
        if self.at(b'}') {
            if cfg!(feature = "std-surface") {
                self.one_elements.insert(start);
            }
        } else if !self.at(b',') {
            return Ok(None);
        }
        while self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.at(b'}') {
                break;
            }
            elements.push(self.parse_expr()?);
            self.skip_ws_and_newlines();
        }
        self.skip_ws_and_newlines();
        self.expect(b'}')?;
        Ok(Some(Node::SetLit {
            elements,
            span: Span::new(start, self.pos),
        }))
    }
}
