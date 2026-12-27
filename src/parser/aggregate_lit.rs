// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Collection constructors `map<K, V>.new()`, tuples and grouping parentheses, and record literals.

use super::{P, ParseError};
use crate::ast::{Node, Span};

impl P<'_> {
    /// Parse a generic-type STATIC CONSTRUCTOR `Type<args>.method(args)` after the
    /// `Type` name (`map`/`set`/`array`) has been read and the cursor is at `<`.
    /// Returns `Some(Call)` mapping to the runtime constructor (`map_new` for
    /// map/set, `vec_new` for array) — or `None` (cursor fully restored) when it
    /// is NOT actually a `<…>.method(…)` form, so a real `map < x` comparison or
    /// any other use parses normally.
    pub(super) fn try_parse_collection_ctor(
        &mut self,
        type_name: &str,
        start: usize,
    ) -> Result<Option<Node>, ParseError> {
        let saved = self.pos;
        // Consume a balanced `<…>` (handles nested generics like
        // `map<string, array<string>>`).
        debug_assert!(self.at(b'<'));
        let mut depth: i32 = 0;
        loop {
            if self.at_end() {
                self.pos = saved;
                return Ok(None);
            }
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'<' {
                depth += 1;
            } else if c == b'>' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
        self.skip_ws();
        if !self.eat(b'.') {
            self.pos = saved;
            return Ok(None);
        }
        let method = match self.word() {
            Some(w) => w.to_string(),
            None => {
                self.pos = saved;
                return Ok(None);
            }
        };
        self.skip_ws();
        if !self.eat(b'(') {
            self.pos = saved;
            return Ok(None);
        }
        let mut args = Vec::new();
        self.skip_ws_and_newlines();
        if !self.at(b')') {
            args.push(self.parse_call_arg()?);
            loop {
                self.skip_ws_and_newlines();
                if !self.eat(b',') {
                    break;
                }
                self.skip_ws_and_newlines();
                if self.at(b')') {
                    break;
                }
                args.push(self.parse_call_arg()?);
            }
        }
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        // map/set are both the std.map runtime; array is std.vec.
        let prefix = if type_name == "array" {
            "vec"
        } else {
            type_name
        };
        let callee = if method == "new" && type_name == "set" {
            "map_new".to_string()
        } else {
            format!("{prefix}_{method}")
        };
        self.spelling.collection_ctors.push(span);
        Ok(Some(Node::Call { callee, args, span }))
    }

    pub(super) fn parse_tuple_or_paren(&mut self) -> Result<Node, ParseError> {
        self.ungrouped(Self::tuple_or_paren)
    }

    fn tuple_or_paren(&mut self) -> Result<Node, ParseError> {
        let start = self.pos;
        self.expect(b'(')?;
        let mut items = Vec::new();
        // `(e,)` is a tuple of one element, `(e)` is `e`.
        let mut comma = false;
        self.skip_ws_and_newlines();
        if !self.at(b')') {
            items.push(self.inner_expr()?);
            loop {
                self.skip_ws_and_newlines();
                if !self.eat(b',') {
                    break;
                }
                comma = true;
                self.skip_ws_and_newlines();
                if self.at(b')') {
                    break;
                }
                items.push(self.inner_expr()?);
            }
        }
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        if items.len() == 1 && !comma && self.transparent_parens {
            Ok(items.remove(0))
        } else if items.len() == 1 && !comma {
            Ok(Node::Paren(
                Box::new(items.into_iter().next().unwrap()),
                span,
            ))
        } else {
            Ok(Node::Tuple {
                elements: items,
                span,
            })
        }
    }

    /// Phase 10.6 lookahead: from a position right at `{`, decide whether
    /// the brace opens a struct-literal body (`{ ident : ...` or `{}`) or
    /// some other construct that happens to follow an identifier. Pure
    /// lookahead — does not consume input. Returns false on shapes that
    /// look like blocks of statements rather than `field: value` pairs.
    pub(super) fn struct_lit_body_ahead(&self) -> bool {
        let mut i = self.pos;
        if i >= self.b.len() || self.b[i] != b'{' {
            return false;
        }
        i += 1;
        // Skip whitespace and newlines.
        while i < self.b.len()
            && (self.b[i] == b' ' || self.b[i] == b'\t' || self.b[i] == b'\n' || self.b[i] == b'\r')
        {
            i += 1;
        }
        // Empty body `{ }` is a valid (zero-field) struct literal, except in a head.
        if i < self.b.len() && self.b[i] == b'}' {
            return self.empty_brace_is_record();
        }
        // First non-whitespace token must be an identifier.
        let id_start = i;
        while i < self.b.len() && (self.b[i].is_ascii_alphanumeric() || self.b[i] == b'_') {
            i += 1;
        }
        if i == id_start {
            return false;
        }
        // After the identifier, skip whitespace and look for `:` that is NOT
        // followed by another `:` (which would be `::`, a path separator, not
        // a struct-field colon).
        while i < self.b.len() && (self.b[i] == b' ' || self.b[i] == b'\t') {
            i += 1;
        }
        i < self.b.len() && self.b[i] == b':' && self.b.get(i + 1).copied() != Some(b':')
    }

    /// Phase 10.6: parse `Name { field: value, field: value, ... }` after
    /// the name identifier has already been consumed by the caller.
    pub(super) fn parse_struct_literal(
        &mut self,
        name: String,
        start: usize,
    ) -> Result<Node, ParseError> {
        self.expect(b'{')?;
        let mut fields: Vec<crate::ast::StructLitField> = Vec::new();
        self.skip_ws_and_newlines();
        self.refuse_record_in_head()?;
        while !self.at(b'}') && !self.at_end() {
            let f_start = self.pos;
            let f_name = self
                .word()
                .ok_or_else(|| self.err("expected struct field name".into()))?
                .to_string();
            self.skip_ws();
            if !self.eat(b':') {
                return Err(self.err("expected `:` after struct field name".into()));
            }
            self.skip_ws_and_newlines();
            let value = self.inner_expr()?;
            let f_span = Span::new(f_start, self.pos);
            fields.push(crate::ast::StructLitField {
                name: f_name,
                value,
                span: f_span,
            });
            self.skip_ws_and_newlines();
            if self.eat(b',') {
                self.skip_ws_and_newlines();
            } else {
                break;
            }
        }
        self.skip_ws_and_newlines();
        if !self.eat(b'}') {
            return Err(self.err("expected `}` to close struct literal".into()));
        }
        let span = Span::new(start, self.pos);
        Ok(Node::StructLit { name, fields, span })
    }
}
