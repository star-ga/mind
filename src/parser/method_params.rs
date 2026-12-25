// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The parameter list of a method, with its receiver `self`.

use super::{P, ParseError};
use crate::ast::{Param, Span, TypeAnn};

impl P<'_> {
    /// Parse a method parameter list `( self, p: T, ... )` (#268 Phase 1).
    ///
    /// The FIRST parameter may be a bare `self` receiver (no `: T`); its type is
    /// synthesized as `Named(self_ty)` — `"Self"` for a trait signature, the impl
    /// type for an `impl` block. Every other parameter is a normal `name: T`.
    pub(super) fn parse_method_params(&mut self, self_ty: &str) -> Result<Vec<Param>, ParseError> {
        self.expect(b'(')?;
        let mut params = Vec::new();
        self.skip_ws_and_newlines();
        if !self.at(b')') {
            params.push(self.parse_method_param(self_ty, params.is_empty())?);
            loop {
                self.skip_ws_and_newlines();
                if !self.eat(b',') {
                    break;
                }
                self.skip_ws_and_newlines();
                if self.at(b')') {
                    break;
                }
                let first = params.is_empty();
                params.push(self.parse_method_param(self_ty, first)?);
            }
        }
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        Ok(params)
    }

    /// Parse one method parameter. When `first` and the word is exactly `self`
    /// (not followed by `:`), it is the receiver — typed to `Named(self_ty)`.
    fn parse_method_param(&mut self, self_ty: &str, first: bool) -> Result<Param, ParseError> {
        self.skip_ws_and_newlines();
        let start = self.pos;
        if first && self.cur_word() == b"self" {
            // Peek past `self` to see if a `: T` annotation follows.
            let after = start + 4;
            let mut j = after;
            while j < self.b.len() && (self.b[j] == b' ' || self.b[j] == b'\t') {
                j += 1;
            }
            if j >= self.b.len() || self.b[j] != b':' {
                self.pos = after;
                let span = Span::new(start, self.pos);
                return Ok(Param {
                    name: "self".to_string(),
                    ty: TypeAnn::Named(self_ty.to_string()),
                    span,
                });
            }
        }
        self.parse_param()
    }
}
