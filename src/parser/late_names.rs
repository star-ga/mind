// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means when its declaration can stand below the use.
//!
//! The parser reads `E.V` as a variant only after `enum E`, and `grad(x)` as the built-in
//! operator. Both are decided here with the names of the whole file: `Color.Red` above the
//! declaration was a name that a pattern binds, so the arm took every value. `Color.of(1)` above
//! an enum with no variant `of` stays the call of the function `color_of`.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::source_scan::{Region, scan_regions};
use super::transpose_field::below;
use super::{P, ParseError};
use crate::ast::{Literal, Module, Node, Span};

impl P<'_> {
    /// Parse the module of the text, with what each name means in the whole of it.
    pub(super) fn parse_names(&mut self) -> Result<Module, ParseError> {
        let module = self.parse_enums_first()?;
        let mut module = self.bind_local_heads(module)?;
        self.fields_named_t(&mut module);
        Ok(module)
    }

    /// When an `enum` stands below code that can name it, parse once more with the enums of
    /// the whole file.
    fn parse_enums_first(&mut self) -> Result<Module, ParseError> {
        let module = self.parse_module()?;
        if !enum_below_code(&module.items, &mut false) {
            return Ok(module);
        }
        let mut again = P::new(self.src);
        again.enum_names = std::mem::take(&mut self.enum_names);
        again.enum_scope = std::mem::take(&mut self.enum_scope);
        again.eval_import_refs = self.eval_import_refs.take().map(|_| Vec::new());
        *self = again;
        let mut module = self.parse_module()?;
        let mut enums = Vec::new();
        enums_of(&module.items, &mut enums);
        for item in &mut module.items {
            keep_type_calls(item, self.src, &enums);
        }
        Ok(module)
    }

    /// Does the file declare a free function `name`? Then `name(..)` calls it and not the
    /// built-in form of that name.
    // shortcut: one scan of the text for each call of that name; keep the answer when a
    // program has so many calls that the scans can be measured.
    pub(super) fn own_function(&self, name: &str) -> bool {
        let mut texts = Vec::new();
        scan_regions(self.b, |region| {
            let (Region::Comment(from, to)
            | Region::Range(from, to)
            | Region::Str(from, to)
            | Region::Bare(from, to)
            | Region::Apostrophe(from, to)) = region;
            texts.push(from..to);
        });
        (0..self.b.len()).any(|at| {
            self.b[at..].starts_with(b"fn")
                && (at == 0 || !Self::is_ident_cont(self.b[at - 1]))
                && !texts.iter().any(|text| text.contains(&at))
                && free_head(&self.b[at + 2..], name.as_bytes())
        })
    }
}

/// Is `rest`, the text behind `fn`, the head of a function `name` that is no method?
fn free_head(rest: &[u8], name: &[u8]) -> bool {
    let spaced = rest.first().is_some_and(u8::is_ascii_whitespace);
    let Some(rest) = rest.trim_ascii_start().strip_prefix(name) else {
        return false;
    };
    let rest = rest.trim_ascii_start();
    let Some(params) = rest.strip_prefix(b"(") else {
        return spaced && rest.starts_with(b"<");
    };
    let first = params.trim_ascii_start();
    let method = first
        .strip_prefix(b"self")
        .is_some_and(|after| after.first().is_none_or(|b| !P::is_ident_cont(*b)));
    spaced && !method
}

/// One enum of the text: its name, where it stands, and its variants.
type Declared = (String, usize, Vec<String>);

/// Each enum of `items`, also in the module blocks.
fn enums_of(items: &[Node], out: &mut Vec<Declared>) {
    for item in items {
        match item {
            Node::EnumDef {
                name,
                variants,
                span,
                ..
            } => {
                let variants = variants.iter().map(|v| v.name.clone()).collect();
                out.push((name.clone(), span.start(), variants));
            }
            Node::Block { stmts, .. } => enums_of(stmts, out),
            _ => {}
        }
    }
}

/// `Color.of(1)` above each `enum Color`, where none has a variant `of`, is the call on the type
/// that it was before the enum was known. A name of a variant begins with a capital letter, so
/// another one that no enum has is still said to be no variant.
fn keep_type_calls(node: &mut Node, src: &str, enums: &[Declared]) {
    if let Node::Call { callee, args, span } = node {
        let call = callee.split_once("::").filter(|(owner, method)| {
            let dotted = src[span.start()..].strip_prefix(owner);
            let mut named = enums.iter().filter(|(name, ..)| name == owner).peekable();
            method.starts_with(|c: char| c.is_ascii_lowercase())
                && dotted.is_some_and(|rest| rest.starts_with('.'))
                && named.peek().is_some()
                && named.all(|(_, at, all)| *at > span.start() && !all.iter().any(|v| v == method))
        });
        if let Some((owner, method)) = call {
            let head = Span::new(span.start(), span.start() + owner.len());
            *node = Node::MethodCall {
                receiver: Box::new(Node::Lit(Literal::Ident(owner.to_string()), head)),
                method: method.to_string(),
                args: std::mem::take(args),
                span: *span,
            };
        }
    }
    for part in below(node) {
        keep_type_calls(part, src, enums);
    }
}

/// Is there an `enum` below an item that can name one? `code` says whether one was passed.
fn enum_below_code(items: &[Node], code: &mut bool) -> bool {
    items.iter().any(|item| match item {
        Node::Import { .. } | Node::StructDef { .. } | Node::TypeAlias { .. } => false,
        Node::EnumDef { .. } => *code,
        Node::Block { stmts, .. } => enum_below_code(stmts, code),
        _ => {
            *code = true;
            false
        }
    })
}
