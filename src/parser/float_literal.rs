// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a float literal.

use super::P;
use crate::ast::{Literal, Node, Span};
use crate::parser::ParseError;

impl P<'_> {
    /// The literal with the text `text`, which starts at `start` and ends here.
    ///
    /// `str::parse` rounds to the nearest value, ties to even, in software: it reads neither a
    /// locale nor the libc, so one text has one bit pattern on every host. Do not use another
    /// routine here. A literal whose `f64` rounds to another `f32` than its text is noted.
    pub(super) fn float_literal(&mut self, text: &str, start: usize) -> Result<Node, ParseError> {
        let double: f64 = text.parse().map_err(|_| self.err("invalid float".into()))?;
        let span = Span::new(start, self.pos);
        if let Ok(single) = text.parse::<f32>() {
            if single != double as f32 {
                self.spelling.single_floats.push((span, double, single));
            }
        }
        Ok(Node::Lit(Literal::Float(double), span))
    }
}
