// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for an operator behind the closing brace of a form that begins a statement.
//!
//! An `if`, a `match`, a block, a `region`, a `while`, a `for` and a `loop` end there at their `}`, so
//! nothing takes the value: `while c { } - 3` gave -3 and `{ 10 } - 3` gave 7. On the next line the
//! operator begins a statement of its own, and in parentheses the form is an operand.

use super::{Cx, Node};
use crate::ast::Span;

/// The words that begin such a form.
const WORDS: [&str; 6] = ["if", "match", "region", "while", "for", "loop"];

/// The operator that `text` begins with, on the same line. A `(` or a `[` begins a statement.
fn operator(text: &str) -> Option<&str> {
    let text = text.trim_start_matches([' ', '\t']);
    // A comment is no operator.
    if text.starts_with("//") || text.starts_with("/*") {
        return None;
    }
    if text.starts_with("as ") {
        return Some("as");
    }
    let sign = |c: char| "+-*/%&|^~!<>=?@".contains(c);
    let end = text.find(|c| !sign(c)).unwrap_or(text.len());
    let whole = text.get(..end).filter(|sign| !sign.is_empty())?;
    Some(match whole.starts_with(['-', '!', '~']) {
        true => &whole[..1],
        false => whole,
    })
}

/// The first operand of `node`, at any depth.
fn leftmost(node: &Node) -> &Node {
    match node {
        Node::Binary { left, .. } | Node::Logical { left, .. } => leftmost(left),
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, .. } => leftmost(left),
        Node::As { expr: inner, .. } | Node::Try { inner, .. } => leftmost(inner),
        Node::IndexAccess { receiver, .. } | Node::SliceRange { receiver, .. } => {
            leftmost(receiver)
        }
        _ => node,
    }
}

impl Cx<'_, '_> {
    /// Does the text at `at` begin with one of these forms?
    fn begins_with_a_form(&self, at: Span) -> bool {
        let text = self.src.get(at.start()..at.end()).unwrap_or_default();
        let word = |word: &str| {
            let behind = text.strip_prefix(word);
            behind.is_some_and(|rest| rest.starts_with([' ', '\t', '\n', '{', '(']))
        };
        text.ends_with('}') && (text.starts_with('{') || WORDS.iter().any(|w| word(w)))
    }

    /// Refuse the operator behind the form that begins `statement`. `true`: there is one.
    pub(super) fn brace_end(&mut self, statement: &Node) -> bool {
        let form = leftmost(statement).span();
        if form.start() != statement.span().start() || !self.begins_with_a_form(form) {
            return false;
        }
        let behind = self.src.get(form.end()..).unwrap_or_default();
        let Some(sign) = operator(behind) else {
            return false;
        };
        let blanks = behind.len() - behind.trim_start_matches([' ', '\t']).len();
        let at = form.end() + blanks;
        let first = &self.src[form.start()..form.end()];
        let word = WORDS.into_iter().find(|word| first.starts_with(word));
        let (what, shown) = match word {
            Some(word) => (format!("`{word}`"), format!("({word} .. {{ .. }})")),
            None => ("block".to_string(), "({ .. })".to_string()),
        };
        let message = format!(
            "a {what} that begins a statement ends at its `}}`, and nothing takes its value, so \
             `{sign}` cannot stand here: write `{shown} {sign} ..` for a value, or begin the next \
             statement on a new line"
        );
        self.refuse(Span::new(at, at + sign.len()), "E2001", message);
        true
    }
}
