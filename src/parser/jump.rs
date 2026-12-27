// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `break` and `continue`. Neither takes a value.

use super::{P, ParseError};
use crate::ast::{Literal, Node, Pattern, Span};

const NO_VALUE: &str = "takes no value: the literal behind it on the same line would be lost; put `;` or a new line behind the word";
/// The spec catalog row of a missing separator.
const MISSING_SEPARATOR: &str = "E1103";

impl P<'_> {
    pub(super) fn parse_break(&mut self) -> Result<Node, ParseError> {
        let span = self.jump(b"break")?;
        Ok(Node::Break { span })
    }

    pub(super) fn parse_continue(&mut self) -> Result<Node, ParseError> {
        let span = self.jump(b"continue")?;
        Ok(Node::Continue { span })
    }

    fn jump(&mut self, word: &[u8]) -> Result<Span, ParseError> {
        let start = self.pos;
        self.pos += word.len();
        let end = self.pos;
        // `break P { a: 1 }` was `break` and a literal that no program reaches.
        let Some(literal) = literal_at(&self.b[end..]) else {
            return Ok(Span::new(start, end));
        };
        self.pos = end + literal;
        let mut e = self.err(format!("`{}` {NO_VALUE}", String::from_utf8_lossy(word)));
        e.cause_code = Some(MISSING_SEPARATOR);
        Err(e)
    }
}

impl P<'_> {
    /// The pattern `true` or `false`, which was just read. The tree has the numbers 1 and 0 for
    /// them, so the place is kept as the one of a literal is.
    pub(super) fn truth_pattern(&mut self, word: &str) -> Pattern {
        let at = Span::new(self.pos - word.len(), self.pos);
        self.spelling.bool_literals.push((at, word == "true"));
        Pattern::Literal(Literal::Int(i64::from(word == "true")))
    }
}

/// The place of a name with a `{` behind it, on the line that `text` starts in. `loop`, `region`
/// and `else` open a block there and name no struct.
fn literal_at(text: &[u8]) -> Option<usize> {
    let blank = |b: &u8| matches!(b, b' ' | b'\t');
    let at = text.iter().position(|b| !blank(b))?;
    let name = &text[at..];
    let part = |b: &u8| P::is_ident_cont(*b) || matches!(b, b'.' | b':');
    let len = name.iter().position(|b| !part(b))?;
    let opens = name[len..].iter().find(|b| !blank(b)) == Some(&b'{');
    let word = !matches!(&name[..len], b"loop" | b"region" | b"else");
    (opens && word && P::is_ident_start(name[0])).then_some(at)
}
