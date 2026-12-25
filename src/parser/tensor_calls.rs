// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `grad(...)` and the tensor calls that reduce or reshape: sum, mean, reshape, expand_dims,
//! squeeze and transpose.

use super::{P, ParseError};
use crate::ast::{Node, Span};

impl P<'_> {
    pub(super) fn parse_grad_call(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let loss = self.inner_expr()?;
        self.skip_ws_and_newlines();
        // Optional wrt=[...]
        let wrt = if self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.eat_keyword("wrt") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                self.expect(b'[')?;
                let mut vars = Vec::new();
                self.skip_ws();
                if !self.at(b']') {
                    let w = self
                        .word()
                        .ok_or_else(|| self.err("expected variable name".into()))?;
                    vars.push(w.to_string());
                    loop {
                        self.skip_ws();
                        if !self.eat(b',') {
                            break;
                        }
                        self.skip_ws();
                        if self.at(b']') {
                            break;
                        }
                        let w = self
                            .word()
                            .ok_or_else(|| self.err("expected variable name".into()))?;
                        vars.push(w.to_string());
                    }
                }
                self.skip_ws();
                self.expect(b']')?;
                vars
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallGrad {
            loss: Box::new(loss),
            wrt,
            span,
        })
    }

    fn parse_reduce_args(&mut self) -> Result<(Vec<i32>, bool), ParseError> {
        let mut axes = Vec::new();
        let mut keepdims = false;
        while self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.at_keyword(b"axes") {
                self.pos += 4;
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                axes = self.axes_list()?;
            } else if self.at_keyword(b"keepdims") {
                self.pos += 8;
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                if self.eat_keyword("true") {
                    keepdims = true;
                } else if self.eat_keyword("false") {
                    keepdims = false;
                } else {
                    return Err(self.err("expected 'true' or 'false'".into()));
                }
            } else {
                break;
            }
            self.skip_ws_and_newlines();
        }
        Ok((axes, keepdims))
    }

    pub(super) fn parse_tensor_sum(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        let (axes, keepdims) = self.parse_reduce_args()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTensorSum {
            x: Box::new(x),
            axes,
            keepdims,
            span,
        })
    }

    pub(super) fn parse_tensor_mean(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        let (axes, keepdims) = self.parse_reduce_args()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTensorMean {
            x: Box::new(x),
            axes,
            keepdims,
            span,
        })
    }

    pub(super) fn parse_tensor_reshape(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        let dims = self.dim_list_parens()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallReshape {
            x: Box::new(x),
            dims,
            span,
        })
    }

    pub(super) fn parse_tensor_expand_dims(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("axis") {
            return Err(self.err("expected 'axis='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let axis = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallExpandDims {
            x: Box::new(x),
            axis,
            span,
        })
    }

    pub(super) fn parse_tensor_squeeze(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        let axes = if self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.eat_keyword("axes") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                self.axes_list()?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallSqueeze {
            x: Box::new(x),
            axes,
            span,
        })
    }

    pub(super) fn parse_tensor_transpose(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        let axes = if self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.eat_keyword("axes") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                Some(self.axes_list()?)
            } else {
                None
            }
        } else {
            None
        };
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTranspose {
            x: Box::new(x),
            axes,
            span,
        })
    }
}
