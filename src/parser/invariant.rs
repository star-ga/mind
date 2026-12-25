// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `invariant` block, and the check that the comment scan and the parser read the same ones.

#[cfg(feature = "std-surface")]
use super::source_scan::{field_value_end, gap};
use super::trivia::Code;
use super::{P, ParseError};
use crate::ast::Module;
#[cfg(feature = "std-surface")]
use crate::ast::{Node, Span};

impl P<'_> {
    /// Parse the module of `code`, whose text this parser reads.
    ///
    /// The scan takes `invariant NAME {` for a block wherever it stands, and in a block the text
    /// of a field has its own rules for quotes. In `x.invariant i { .. }` the parser reads a field and a
    /// record instead. Then the scan may have blanked a part of a string: refuse the text.
    pub(super) fn parse_code(&mut self, code: &Code<'_>) -> Result<Module, ParseError> {
        code.direction.clone()?;
        let parsed = self.parse_names();
        let read_to = parsed.as_ref().map_or_else(|e| e.offset, |_| self.pos);
        let misread = |at: &&usize| {
            **at < read_to && {
                let field = self.field_values.range(..=*at).next_back();
                !field.is_some_and(|(_, end)| *at < end)
            }
        };
        match code.field_marks.iter().find(misread) {
            Some(&offset) => Err(ParseError {
                offset,
                message: "`invariant` before a name and `{` opens a block; it is none here, so \
                          write the name and the `{` on a new line"
                    .into(),
                cause_code: None,
            }),
            None => parsed,
        }
    }

    /// Parse `invariant NAME { ... }` — a governance/DIFC contract declaration.
    ///
    /// The invariant is a MIND-Law governance construct (a `description` plus one
    /// or more `check(...)` predicates). It is NOT part of the executable lowering:
    /// the native compiler accepts the whole `{ ... }` body as opaque and emits a
    /// transparent empty block, so a module that declares invariants compiles to
    /// native code while the governance tooling consumes the contract separately.
    ///
    /// The value of a field ends where the comment scan ends it (`source_scan.rs`), so a `}`
    /// inside a string or a comment does not close the block prematurely.
    #[cfg(feature = "std-surface")]
    pub(super) fn parse_invariant_block(&mut self) -> Result<Node, ParseError> {
        let start = self.pos;
        self.pos += "invariant".len();
        self.skip_ws();
        // Block name (`invariant evidence_per_edge { ... }`). Required so each
        // predicate becomes the callable free fn `NAME_pred`.
        let name = self
            .word()
            .ok_or_else(|| self.err("expected invariant name".into()))?
            .to_string();
        self.invariants.push(name.clone());
        self.skip_ws_and_newlines();
        if !self.eat(b'{') {
            return Err(self.err("expected `{` to open invariant block".into()));
        }
        // Each predicate `pred(params): ret { body }` lowers to a `pub fn`
        // named `NAME_pred`, enabling the `NAME.pred(args)` call site (rewritten
        // to a bare `NAME_pred(args)` call by the method-call desugar). Other
        // fields (`description: "…"`) are metadata and produce no code. Brace /
        // string / comment handling stays so unrecognised content cannot close
        // the block prematurely.
        let mut fndefs: Vec<Node> = Vec::new();
        loop {
            self.pos = gap(self.b, self.pos, true, &mut |_| {});
            if self.at_end() {
                return Err(self.err("unterminated invariant block".into()));
            }
            if self.eat(b'}') {
                break;
            }
            let field_start = self.pos;
            let ident = self
                .word()
                .ok_or_else(|| self.err("expected invariant field or predicate".into()))?
                .to_string();
            self.skip_ws();
            if self.at(b'(') {
                // Predicate definition `ident(params): ret { body }`.
                self.expect(b'(')?;
                let mut params = Vec::new();
                self.skip_ws_and_newlines();
                if !self.at(b')') {
                    params.push(self.parse_param()?);
                    loop {
                        self.skip_ws_and_newlines();
                        if !self.eat(b',') {
                            break;
                        }
                        self.skip_ws_and_newlines();
                        if self.at(b')') {
                            break;
                        }
                        params.push(self.parse_param()?);
                    }
                }
                self.skip_ws_and_newlines();
                self.expect(b')')?;
                self.skip_ws_and_newlines();
                // Return type: the predicate form uses `: T`; also accept `-> T`.
                let ret_type = if self.eat(b':') {
                    self.skip_ws_and_newlines();
                    Some(self.type_ann()?)
                } else if self.starts_with(b"->") {
                    self.pos += 2;
                    self.skip_ws_and_newlines();
                    Some(self.type_ann()?)
                } else {
                    None
                };
                self.skip_ws_and_newlines();
                self.nest(|p| p.expect(b'{'))?;
                // `?` in the predicate takes the family of its result, as in a function.
                let outer = std::mem::replace(&mut self.current_fn_ret, ret_type.clone());
                let body = self.parse_fn_body_stmts();
                self.current_fn_ret = outer;
                let body = body?;
                self.skip_ws_and_newlines();
                self.expect(b'}')?;
                let span = Span::new(field_start, self.pos);
                fndefs.push(Node::FnDef(
                    Box::new(crate::ast::FnDefData {
                        is_pub: true,
                        is_test: false,
                        name: self.link_name(&name, &ident),
                        type_params: Vec::new(),
                        params,
                        ret_type,
                        body,
                        reap_threshold: None,
                        attrs: Vec::new(),
                    }),
                    span,
                ));
            } else if self.eat(b':') {
                // Metadata field (`description: "…"`): consume one value and
                // drop it — invariant metadata produces no executable code.
                self.skip_ws_and_newlines();
                let end = field_value_end(self.b, self.pos, &mut |_| {});
                self.field_values.insert(self.pos, end);
                self.pos = end;
            } else {
                return Err(self.err(format!(
                    "unexpected token in invariant block after `{ident}`"
                )));
            }
        }
        let span = Span::new(start, self.pos);
        Ok(Node::Block {
            stmts: fndefs,
            span,
        })
    }
}
