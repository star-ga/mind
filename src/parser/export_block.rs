// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The export forms: a block, a bare list, and a category with names.

use super::{P, ParseError};
use crate::ast::{Node, Span};

impl P<'_> {
    /// Parse export forms:
    ///   - `export { name1, name2 }` (block list)
    ///   - `export name1, name2` (bare list)
    ///   - `export const NAME1, NAME2, ...` (category + names)
    ///   - `export fn f1, f2`, `export type T1`, `export struct S`,
    ///     `export enum E` (category + names)
    pub(super) fn parse_export_block(&mut self) -> Result<Node, ParseError> {
        let start = self.pos;
        self.pos += 6; // "export"
        self.skip_ws();
        let mut names = Vec::new();
        let mut category: Option<String> = None;
        if self.eat(b'{') {
            self.skip_ws_and_newlines();
            while !self.at(b'}') && !self.at_end() {
                if let Some(n) = self.word() {
                    names.push(n.to_string());
                } else {
                    return Err(self.err("expected export name".into()));
                }
                self.skip_ws();
                if self.eat(b',') {
                    self.skip_ws_and_newlines();
                } else {
                    break;
                }
            }
            self.skip_ws_and_newlines();
            if !self.eat(b'}') {
                return Err(self.err("expected `}` to close export list".into()));
            }
        } else {
            // Optional category keyword: const | type | fn | struct | enum, kept for the printer.
            for kw in ["const", "type", "fn", "struct", "enum"] {
                if self.at_keyword(kw.as_bytes()) {
                    self.pos += kw.len();
                    category = Some((*kw).to_string());
                    self.skip_ws();
                    break;
                }
            }
            // Comma-separated bare list
            while let Some(n) = self.word() {
                names.push(n.to_string());
                self.skip_ws();
                if self.eat(b',') {
                    self.skip_ws_and_newlines();
                } else {
                    break;
                }
            }
        }
        self.skip_ws();
        self.eat(b';');
        let span = Span::new(start, self.pos);
        Ok(Node::Export {
            names,
            category,
            span,
        })
    }
}
