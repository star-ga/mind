// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `{` in expression position: a block or a map or set literal (row 193).
//!
//! The grammar (`BlockExpression` of `spec/v1.0/grammar-syntax.ebnf`) makes every `{ ... }`
//! in expression position a block whose tail expression is its value. The map `{ k: v }` and
//! the set `{ a, b }` are extensions of this compiler that the grammar does not have, so
//! each keeps its form only where its first element is followed by `:` or `,`. A brace of
//! one element, with or without statements, is a block: a one-element set is `{ a, }`.
//! The choice is made by a lookahead that reads no node, so a nest of braces is read once
//! per level and never twice. A MIND parser replaces this file with the rest of the parser.
//!
//! The block is a `std-surface` form, like `while`: the low-level-only subset
//! (`--no-default-features`) refuses it by name, so no text has two meanings in two profiles.

use super::{P, ParseError, StmtKw, stmt_keyword};
use crate::ast::{Node, Span};

/// A statement keyword opens a block: the `:` of `let x: T` is not a map colon.
fn opens_block(word: &[u8]) -> bool {
    matches!(
        stmt_keyword(word),
        Some(
            StmtKw::Let
                | StmtKw::For
                | StmtKw::While
                | StmtKw::Loop
                | StmtKw::If
                | StmtKw::Return
                | StmtKw::Break
                | StmtKw::Continue
                | StmtKw::Assert
                | StmtKw::Print
                | StmtKw::Region
        )
    )
}

impl P<'_> {
    /// Parse the `{` at the cursor in expression position.
    pub(super) fn parse_brace_expr(&mut self) -> Result<Node, ParseError> {
        if self.brace_is_literal() {
            return self.parse_map_lit();
        }
        if !cfg!(feature = "std-surface") {
            return Err(self.err(
                "a block in expression position needs the `std-surface` feature \
                 (a set of one element is `{ a, }`)"
                    .into(),
            ));
        }
        let start = self.pos;
        self.nest(|p| p.expect(b'{'))?;
        let stmts = self.parse_fn_body_stmts()?;
        self.skip_ws_and_newlines();
        self.expect(b'}')?;
        Ok(Node::Block {
            stmts,
            span: Span::new(start, self.pos),
        })
    }

    /// Parse a brace literal: a MAP `{ key: value, … }` (colon-separated) or a
    /// SET `{ a, b, c }` (comma-separated, no colons). Disambiguated by the
    /// token after the first element: `:` → map, `,`/`}` → set. The empty `{}`
    /// is a MapLit (both lower to `map_new`). Trailing comma allowed.
    pub(super) fn parse_map_lit(&mut self) -> Result<Node, ParseError> {
        let start = self.pos;
        self.expect(b'{')?;
        self.skip_ws_and_newlines();
        if self.at(b'}') {
            self.pos += 1;
            return Ok(Node::MapLit {
                entries: Vec::new(),
                span: Span::new(start, self.pos),
            });
        }
        // Parse the first element, then decide map vs set by the next token.
        let first = self.parse_expr()?;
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
            return Ok(Node::MapLit {
                entries,
                span: Span::new(start, self.pos),
            });
        }
        // SET: `{ a, b, c }`.
        let mut elements: Vec<Node> = vec![first];
        self.skip_ws_and_newlines();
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
        Ok(Node::SetLit {
            elements,
            span: Span::new(start, self.pos),
        })
    }

    /// Is the `{` at the cursor the start of `{}`, `{ k: v, .. }` or `{ a, .. }`?
    ///
    /// Reads the first element only: up to its `:` or `,` at the depth of the brace, which
    /// makes a literal, or its `;`, `}` or assignment `=`, which makes a block. Groups
    /// `( )`, `[ ]` and `{ }`, strings, character literals and comments are skipped whole.
    fn brace_is_literal(&self) -> bool {
        let b = self.b;
        let mut i = self.pos + 1;
        while i < b.len() && b[i].is_ascii_whitespace() {
            i += 1;
        }
        if b.get(i) == Some(&b'}') {
            return true;
        }
        let word_end = b[i..]
            .iter()
            .position(|c| !(c.is_ascii_alphanumeric() || *c == b'_'))
            .map_or(b.len(), |n| i + n);
        if opens_block(&b[i..word_end]) {
            return false;
        }
        let mut depth = 0usize;
        while i < b.len() {
            match b[i] {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                q @ (b'"' | b'\'') => {
                    i += 1;
                    while i < b.len() && b[i] != q {
                        i += if b[i] == b'\\' { 2 } else { 1 };
                    }
                }
                b'/' if b.get(i + 1) == Some(&b'/') => {
                    while i < b.len() && b[i] != b'\n' {
                        i += 1;
                    }
                }
                b':' if depth == 0 => {
                    if b.get(i + 1) == Some(&b':') {
                        i += 1;
                    } else {
                        return true;
                    }
                }
                b',' if depth == 0 => return true,
                b';' if depth == 0 => return false,
                b'=' if depth == 0 => {
                    let prev = if i > 0 { b[i - 1] } else { 0 };
                    let next = b.get(i + 1).copied().unwrap_or(0);
                    if !matches!(prev, b'=' | b'!' | b'<' | b'>') && !matches!(next, b'=' | b'>') {
                        return false;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }
}
