// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The tensor calls that select (index, slice, slice_stride, gather) and compute (dot, rand,
//! matmul, relu, conv2d).

use super::{P, ParseError};
use crate::ast::{Node, Span};
use crate::types::ConvPadding;

impl P<'_> {
    pub(super) fn parse_tensor_index(&mut self, start: usize) -> Result<Node, ParseError> {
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
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("i") {
            return Err(self.err("expected 'i='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let i = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallIndex {
            x: Box::new(x),
            axis,
            i,
            span,
        })
    }

    pub(super) fn parse_tensor_slice(&mut self, start: usize) -> Result<Node, ParseError> {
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
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("start") {
            return Err(self.err("expected 'start='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let s = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("end") {
            return Err(self.err("expected 'end='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let e = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallSlice {
            x: Box::new(x),
            axis,
            start: s,
            end: e,
            span,
        })
    }

    pub(super) fn parse_tensor_slice_stride(&mut self, start: usize) -> Result<Node, ParseError> {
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
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("start") {
            return Err(self.err("expected 'start='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let s = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("end") {
            return Err(self.err("expected 'end='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let e = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        if !self.eat_keyword("step") {
            return Err(self.err("expected 'step='".into()));
        }
        self.skip_ws();
        self.expect(b'=')?;
        let step = self.signed_int()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallSliceStride {
            x: Box::new(x),
            axis,
            start: s,
            end: e,
            step,
            span,
        })
    }

    pub(super) fn parse_tensor_gather(&mut self, start: usize) -> Result<Node, ParseError> {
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
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        // Optional "idx=" prefix — only consume if '=' follows
        if self.at_keyword(b"idx") {
            let saved = self.pos;
            self.pos += 3;
            self.skip_ws();
            if self.eat(b'=') {
                self.skip_ws_and_newlines();
            } else {
                self.pos = saved; // not a keyword arg, restore
            }
        }
        let idx = self.parse_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallGather {
            x: Box::new(x),
            axis,
            idx: Box::new(idx),
            span,
        })
    }

    pub(super) fn parse_tensor_dot(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let a = self.inner_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        let b = self.inner_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallDot {
            a: Box::new(a),
            b: Box::new(b),
            span,
        })
    }

    pub(super) fn parse_tensor_rand(&mut self, start: usize) -> Result<Node, ParseError> {
        // tensor.rand(d0, d1, ...) → random-filled f32 tensor
        self.expect(b'(')?;
        let mut dims = Vec::new();
        self.skip_ws_and_newlines();
        let d = self
            .digits()
            .ok_or_else(|| self.err("expected dimension".into()))?;
        dims.push(
            d.parse::<usize>()
                .map_err(|_| self.err("invalid dimension".into()))?,
        );
        loop {
            self.skip_ws_and_newlines();
            if !self.at(b',') {
                break;
            }
            self.advance(); // consume the comma
            self.skip_ws_and_newlines();
            let d = self
                .digits()
                .ok_or_else(|| self.err("expected dimension".into()))?;
            dims.push(
                d.parse::<usize>()
                    .map_err(|_| self.err("invalid dimension".into()))?,
            );
        }
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTensorRand { shape: dims, span })
    }

    pub(super) fn parse_tensor_matmul(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let a = self.inner_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        let b = self.inner_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallMatMul {
            a: Box::new(a),
            b: Box::new(b),
            span,
        })
    }

    pub(super) fn parse_tensor_relu(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.inner_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTensorRelu {
            x: Box::new(x),
            span,
        })
    }

    pub(super) fn parse_tensor_conv2d(&mut self, start: usize) -> Result<Node, ParseError> {
        self.expect(b'(')?;
        self.skip_ws_and_newlines();
        let x = self.parse_expr()?;
        self.skip_ws_and_newlines();
        self.expect(b',')?;
        self.skip_ws_and_newlines();
        let w = self.parse_expr()?;
        self.skip_ws_and_newlines();
        // Optional keyword args
        let mut stride_h = 1usize;
        let mut stride_w = 1usize;
        let mut padding = ConvPadding::Valid;
        while self.eat(b',') {
            self.skip_ws_and_newlines();
            if self.eat_keyword("stride_h") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                let v = self.signed_int()?;
                if v <= 0 {
                    return Err(self.err("stride must be positive".into()));
                }
                stride_h = v as usize;
            } else if self.eat_keyword("stride_w") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                let v = self.signed_int()?;
                if v <= 0 {
                    return Err(self.err("stride must be positive".into()));
                }
                stride_w = v as usize;
            } else if self.eat_keyword("padding") {
                self.skip_ws();
                self.expect(b'=')?;
                self.skip_ws();
                self.expect(b'"')?;
                let pval = self.string_body();
                padding = ConvPadding::parse(pval)
                    .ok_or_else(|| self.err("padding must be \"valid\" or \"same\"".into()))?;
                self.expect(b'"')?;
            } else {
                break;
            }
            self.skip_ws_and_newlines();
        }
        self.skip_ws_and_newlines();
        self.expect(b')')?;
        let span = Span::new(start, self.pos);
        Ok(Node::CallTensorConv2d {
            x: Box::new(x),
            w: Box::new(w),
            stride_h,
            stride_w,
            padding,
            span,
        })
    }
}
