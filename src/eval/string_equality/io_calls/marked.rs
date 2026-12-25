// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether `print` of a value goes to `printI64`.
//!
//! A name is written by the type that it has at the place of the `print`. The walk of the check
//! knows the scopes: it reads that type and marks the operand when it is an `i64` (see
//! `patterns::mark_operand`). That type is the one of the binding: a later value of another type
//! has to be an `i64` too. The declarations of the function, whatever their scope, decide an
//! expression and a name whose type the walk does not know.

use super::{Names, Source};
use crate::ast::{Literal, Node};

impl<'a> Names<'a> {
    /// Whether `arg` is written with `printI64`.
    pub(super) fn writes_i64(&self, arg: &'a Node) -> bool {
        marked(arg).is_some_and(|name| self.keeps_i64(name)) || self.is_i64(arg, &mut Vec::new())
    }

    /// Whether no assignment of the function gives the `i64` binding `name` another type. Where
    /// each binding of the name declares its type, an assignment changes none.
    fn keeps_i64(&self, name: &'a str) -> bool {
        let sources = self.sources.get(name).map_or(&[][..], Vec::as_slice);
        let declared = |s: &Source| matches!(s, Source::Type(_) | Source::Assigned(_));
        sources.iter().all(declared)
            || sources.iter().all(|source| match source {
                Source::Assigned(value) => self.is_i64(value, &mut vec![name]),
                _ => true,
            })
    }
}

/// The name in parentheses at its own position, which no source text has.
fn marked(arg: &Node) -> Option<&str> {
    let Node::Paren(inner, span) = arg else {
        return None;
    };
    match &**inner {
        Node::Lit(Literal::Ident(name), own) if own == span => Some(name),
        _ => None,
    }
}
