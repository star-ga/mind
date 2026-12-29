// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The value of a decimal integer literal.

use super::P;
use crate::parser::ParseError;

impl P<'_> {
    /// The word of the digits `text`, which end here.
    ///
    /// A number up to `i64::MAX` is that number, and one up to `u64::MAX` keeps its 64 bits:
    /// `14695981039346656037` is the word -3750763034362895579. A number in base 16, 8 or 2 has the
    /// same word, so each decimal one is noted. A larger number is an error.
    pub(super) fn parse_i64_literal(&mut self, text: &str) -> Result<i64, ParseError> {
        if let Ok(number) = text.parse::<i64>() {
            return Ok(number);
        }
        let number = text.parse::<u64>();
        let word = number.map_err(|_| self.err("integer overflow".into()))? as i64;
        self.spelling.whole_numbers.push((self.pos, word));
        Ok(word)
    }
}
