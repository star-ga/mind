// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The numbers of the variants of an enum: `enum E { A = 7, B }` has 7 and 8.

use super::ParseError;
use crate::ast::{EnumVariant, Literal, Node};
use std::collections::BTreeMap;

/// The numbers that the variants of one enum have so far.
#[derive(Default)]
pub(super) struct Numbers {
    /// Each number with the variant that has it: made at the first number that does not go up,
    /// for only such a number can be one that a variant before has.
    taken: Option<BTreeMap<i64, String>>,
    last: Option<i64>,
    highest: Option<i64>,
}

impl Numbers {
    /// The number of the variant `name` at `offset` of the enum `of`: it is `written`, or the one
    /// after the last number. `before` are the variants in front of it.
    pub(super) fn next(
        &mut self,
        of: &str,
        name: &str,
        offset: usize,
        written: Option<Node>,
        before: &[EnumVariant],
    ) -> Result<i64, ParseError> {
        let fault = |code, text: String| ParseError {
            offset,
            message: format!("enum `{of}`: `{name}` {text}"),
            cause_code: Some(code),
        };
        let no_literal =
            "takes an integer literal as its number, with or without a `-`".to_string();
        let number = match &written {
            None => self.last.map_or(Some(0), |last| last.checked_add(1)),
            // The parser keeps a literal above the largest `i64` as a negative word.
            Some(Node::Lit(Literal::Int(word), _)) => (*word >= 0).then_some(*word),
            Some(Node::Neg { operand, .. }) => match **operand {
                Node::Lit(Literal::Int(i64::MIN), _) => Some(i64::MIN),
                Node::Lit(Literal::Int(word), _) => (word >= 0).then_some(-word),
                _ => return Err(fault("E1101", no_literal)),
            },
            Some(_) => return Err(fault("E1101", no_literal)),
        };
        let text = "has a number outside of the range of `i64`";
        let number = number.ok_or_else(|| fault("E2408", text.to_string()))?;
        let up = self.highest.is_none_or(|highest| number > highest);
        if self.taken.is_some() || !up {
            let taken = self.taken.get_or_insert_with(|| {
                let seen = before.iter().map(|v| (v.number, v.name.clone()));
                seen.collect()
            });
            if let Some(other) = taken.insert(number, name.to_string()) {
                let text = format!("has the number {number} of `{other}`");
                return Err(fault("E2720", text));
            }
        }
        self.highest = self.highest.max(Some(number));
        self.last = Some(number);
        Ok(number)
    }
}
