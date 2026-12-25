// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a pattern inside an arm stands in the text: a pattern has no span of its own.
//! The checks of the parser and of the types both name that place.

use std::iter::Peekable;

use crate::ast::{MatchArm, Pattern, Span};
use crate::fmt::tokens::{Tokens, tokens};

/// Where `pattern` stands in `code`, the source of `arm` with blank comments; the arm when it
/// is not found. The path that the parser wrote may name the module in another way, so the last
/// two words must agree.
pub(crate) fn of(code: &str, pattern: &Pattern, arm: &MatchArm) -> Span {
    let start = arm.span.start();
    let text = code.get(start..arm.span.end()).unwrap_or("");
    let mut words = tokens(text).peekable();
    let mut paths = Vec::new();
    // A bare name is looked for only when it is what is asked: a binding is no path.
    let bare = matches!(pattern, Pattern::Ident(_));
    variant_paths(&arm.pattern, bare, &mut paths);
    for (candidate, path) in paths {
        let Some((at, end)) = next_path(&mut words, path) else {
            break;
        };
        if std::ptr::eq(candidate, pattern) {
            return Span::new(start + at, start + end);
        }
    }
    arm.span
}

/// The patterns with a path below `pattern`, in source order; with `bare` the names too.
fn variant_paths<'p>(pattern: &'p Pattern, bare: bool, out: &mut Vec<(&'p Pattern, &'p str)>) {
    match pattern {
        Pattern::EnumVariant { path, args } => {
            out.push((pattern, path));
            args.iter().for_each(|arg| variant_paths(arg, bare, out));
        }
        Pattern::EnumStruct { path, fields } => {
            out.push((pattern, path));
            fields
                .iter()
                .for_each(|(_, field)| variant_paths(field, bare, out));
        }
        Pattern::Tuple(items) => items.iter().for_each(|item| variant_paths(item, bare, out)),
        Pattern::Ident(name) if bare => out.push((pattern, name)),
        Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}

/// The start and the end of the next path that ends like `path`.
fn next_path(words: &mut Peekable<Tokens<'_>>, path: &str) -> Option<(usize, usize)> {
    fn ends(path: &str) -> impl Iterator<Item = &str> {
        path.rsplit([':', '.']).filter(|s| !s.is_empty()).take(2)
    }
    loop {
        let (start, word) = words.next()?;
        if !word.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
            continue;
        }
        let (mut text, mut end) = (word.to_string(), start + word.len());
        while words.next_if(|(_, t)| matches!(*t, "::" | ".")).is_some() {
            let (at, word) = words.next()?;
            text.push_str("::");
            text.push_str(word);
            end = at + word.len();
        }
        // `f: p` names a field.
        let is_field = words.peek().is_some_and(|(_, t)| *t == ":");
        if !is_field && ends(&text).eq(ends(path)) {
            return Some((start, end));
        }
    }
}
