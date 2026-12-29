// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operator behind the closing brace of a form that begins a statement.
//!
//! An `if`, a `match`, a block, a `region`, a `while`, a `for` and a `loop` end there at their `}`, so a
//! later release refuses the operator: on the next line it begins a statement of its own, and in
//! parentheses the form is an operand. This release builds it as before and warns. The value of a
//! `match` and of a block is the left operand, as in parentheses; behind each other form the operator
//! begins a statement of its own, as on the next line. `-` behind an `if` with a value is E2001.

use super::{Cx, Node};
use crate::ast::Span;
#[cfg(feature = "std-surface")]
use crate::type_checker::nerve_walk::walk;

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

/// Does the text at `at` begin with one of these forms?
fn begins_with_a_form(src: &str, at: Span) -> bool {
    let text = src.get(at.start()..at.end()).unwrap_or_default();
    let word = |word: &str| {
        let behind = text.strip_prefix(word);
        behind.is_some_and(|rest| rest.starts_with([' ', '\t', '\n', '{', '(']))
    };
    text.ends_with('}') && (text.starts_with('{') || WORDS.iter().any(|w| word(w)))
}

/// The operator behind the form that begins `statement`, its place, and the form.
fn behind<'s>(src: &'s str, statement: &Node) -> Option<(&'s str, Span, Span)> {
    let form = leftmost(statement).span();
    if form.start() != statement.span().start() || !begins_with_a_form(src, form) {
        return None;
    }
    // The `if` of an `else if` ends where the one around it ends. A comment can end in that word too.
    let before = src.get(..form.start()).unwrap_or_default().trim_end();
    let line = before.rsplit('\n').next().unwrap_or_default();
    if line.ends_with("else") && crate::parser::blank_comments(line).ends_with("else") {
        return None;
    }
    let behind = src.get(form.end()..).unwrap_or_default();
    let sign = operator(behind)?;
    let blanks = behind.len() - behind.trim_start_matches([' ', '\t']).len();
    let at = form.end() + blanks;
    Some((sign, Span::new(at, at + sign.len()), form))
}

/// How a message names the form at `form`, with its article, and how it is written as an operand.
fn named(src: &str, form: Span) -> (String, String) {
    let first = &src[form.start()..form.end()];
    match WORDS.into_iter().find(|word| first.starts_with(word)) {
        Some("if") => (
            "an `if`".to_string(),
            "(if .. { .. } else { .. })".to_string(),
        ),
        Some(word) => (format!("a `{word}`"), format!("({word} .. {{ .. }})")),
        None => ("a block".to_string(), "({ .. })".to_string()),
    }
}

/// Is it `-` behind an `if` whose first branch gives a value? 0.10.8 refused that one.
fn refused_before(statement: &Node, sign: &str) -> bool {
    matches!(
        leftmost(statement),
        Node::If {
            then_branch,
            else_branch: Some(_),
            ..
        } if sign.starts_with('-') && then_branch.last().is_some_and(super::only_a_value)
    )
}

/// The warnings of the type check: each such operator that this release still builds.
#[cfg(feature = "std-surface")]
pub(crate) fn later(items: &[Node], src: &str) -> Vec<(Span, String)> {
    let mut found = Vec::new();
    for item in items {
        walk(item, &mut |node| {
            let lists = match node {
                Node::FnDef(function, _) => vec![&function.body[..]],
                Node::Closure(closure, _) => vec![&closure.body[..]],
                _ => super::lists(node),
            };
            for statement in lists.into_iter().flatten() {
                let Some((sign, at, form)) = behind(src, statement) else {
                    continue;
                };
                if refused_before(statement, sign) {
                    continue;
                }
                let (what, shown) = named(src, form);
                // The parser took the form as an operand when the statement goes on behind it.
                let way = match statement.span().end() > at.start() {
                    true => format!(
                        "takes the value of that form, as before, and from 0.11 on this is refused; \
                         write `{shown} {sign} ..` for this value"
                    ),
                    false => "begins a statement of its own, as before, and from 0.11 on this is \
                              refused; begin it on a new line"
                        .to_string(),
                };
                let message =
                    format!("`{sign}` behind the `}}` of {what} that begins a statement {way}");
                found.push((at, message));
            }
        });
    }
    found
}

impl Cx<'_, '_> {
    /// Is there an operator behind the form that begins `statement`? Refuse it where 0.10.8 did.
    pub(super) fn brace_end(&mut self, statement: &Node) -> bool {
        let Some((sign, at, form)) = behind(self.src, statement) else {
            return false;
        };
        if refused_before(statement, sign) {
            let (what, shown) = named(self.src, form);
            let message = format!(
                "{what} that begins a statement ends at its `}}`, and nothing takes its value, so \
                 `{sign}` cannot stand here: write `{shown} {sign} ..` for a value, or begin the \
                 next statement on a new line"
            );
            self.refuse(at, "E2001", message);
        }
        true
    }
}
