// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The number of arguments of a method of a collection. A method that only reads takes what it
//! takes and reads no surplus argument, so such a program has its value: a warning names the
//! argument. A missing argument, and a surplus one of a method that stores, are refused.

use super::Typer;
use super::ty::Ty;
use crate::ast::{Node, Span};

/// A surplus argument that no code reads.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Unread {
    /// The offsets of the argument in the source.
    pub(crate) at: (usize, usize),
    pub(crate) message: String,
}

/// Is `node` a call of a reading method of this name with more arguments than one may take?
/// The type of the receiver is not asked here.
pub(crate) fn may_be_unread(node: &Node) -> bool {
    let Node::MethodCall { method, args, .. } = node else {
        return false;
    };
    match method.as_str() {
        "len" | "length" => !args.is_empty(),
        "get" | "contains" | "contains_key" | "has" => args.len() > 1,
        _ => false,
    }
}

impl Typer<'_> {
    /// `owner.method(args)`: the number of the arguments against the one that the method takes.
    pub(super) fn method_count(&mut self, owner: &Ty, method: &str, args: &[Node], span: Span) {
        let Some(wants) = self.method_arguments(owner, method) else {
            return;
        };
        if args.len() == wants {
            return;
        }
        let kind = super::vec_element::collection_kind(owner);
        // What the method that reads gives where the thing it asks for is absent.
        let absent = match (kind, method) {
            (_, "len" | "length") | (Some("set"), "contains" | "has") => Some(""),
            (Some("vec"), "get") => Some("; an absent place stops the program"),
            (Some("map"), "get" | "contains_key") => Some("; an absent key gives 0"),
            _ => None,
        };
        let (Some(absent), Some(surplus)) = (absent, args.get(wants)) else {
            let what = "method of a collection with a wrong number of arguments";
            self.decls.refuse(span, what);
            return;
        };
        let place = ["first", "second", "third"].get(wants);
        let place = place.copied().unwrap_or("last");
        let at = surplus.span();
        self.notes.unread.insert(Unread {
            at: (at.start(), at.end()),
            message: format!("the {place} argument of `{method}` is not read{absent}: remove it"),
        });
    }
}
