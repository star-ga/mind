// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The calls of a closure, where its capture is written, and which names are
//! written with a module. Such a name is never a closure or its capture.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::node_children_mut;
use crate::ast::{Literal, Node, SourceSpelling, Span};

/// The spans of the references written with a module: `limits.g`, `limits::g(1)`.
pub(super) type Written = HashSet<Span>;

pub(super) fn written_names(spelling: &SourceSpelling) -> Written {
    spelling.call_qualifiers.iter().map(|(at, _)| *at).collect()
}

/// The captures of one closure, for the rewrite of its body.
pub(super) struct Captured<'a> {
    names: BTreeSet<&'a str>,
    written: &'a Written,
}

impl<'a> Captured<'a> {
    pub(super) fn new(captures: &'a [String], written: &'a Written) -> Self {
        Self {
            names: captures.iter().map(String::as_str).collect(),
            written,
        }
    }

    /// Does a `let` or a pattern of `name` hide a capture?
    pub(super) fn contains(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// Does the name at `at` read a capture?
    pub(super) fn reads(&self, name: &str, at: Span) -> bool {
        self.contains(name) && !self.written.contains(&at)
    }
}

/// The span of the name in the capture list of the closure at `span`: the first
/// name behind the bar. A closure has one capture (the caller refuses the rest).
pub(super) fn capture_name_span(source: &str, span: Span) -> Span {
    let text = source.get(span.start()..span.end()).unwrap_or_default();
    let part = |c: char| c == '_' || c.is_ascii_alphanumeric();
    let mut at = 1;
    while let Some(rest) = text.get(at..).filter(|r| !r.is_empty()) {
        let skip = if rest.starts_with("//") {
            rest.find('\n').unwrap_or(rest.len())
        } else if rest.starts_with(part) {
            let length = rest.find(|c| !part(c)).unwrap_or(rest.len());
            return Span::new(span.start() + at, span.start() + at + length);
        } else {
            rest.chars().next().map_or(1, char::len_utf8)
        };
        at += skip;
    }
    span
}

/// Rewrite a direct closure-application `f(args)` (callee is a closure-local)
/// into `__cl_{span}(f, args)`, recursing through expression positions.
pub(super) fn rewrite_closure_calls(
    node: &mut Node,
    closure_fns: &BTreeMap<String, String>,
    written: &Written,
) {
    if let Node::Call { callee, args, span } = node {
        // Rewrite args first (they may themselves contain closure calls).
        for a in args.iter_mut() {
            rewrite_closure_calls(a, closure_fns, written);
        }
        if let Some(fn_name) = closure_fns.get(callee).filter(|_| !written.contains(span)) {
            let env_ident = Node::Lit(Literal::Ident(callee.clone()), *span);
            let mut new_args = Vec::with_capacity(args.len() + 1);
            new_args.push(env_ident);
            new_args.append(args);
            *node = Node::Call {
                callee: fn_name.clone(),
                args: new_args,
                span: *span,
            };
        }
        return;
    }
    for child in node_children_mut(node) {
        rewrite_closure_calls(child, closure_fns, written);
    }
}
