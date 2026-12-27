// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function inside a function becomes one of the file. Its name is the written one, a mark that no
//! source can write, and its number in the file. A linker and the IR take each character of it.

use crate::ast::{FnDefData, Node, Span, TypeAnn};
use crate::eval::{type_aliases::each_name, type_names::each_type};

use super::{Scope, Walk};

const MARK: &str = "$in";

fn of(written: &str, number: usize) -> String {
    format!("{written}{MARK}{number}")
}

/// Is `name` the name of a function that stands inside a function?
pub(crate) fn is_inner(name: &str) -> bool {
    name.contains(MARK)
}

/// Give the function `node` each type parameter of the functions around it that it writes.
fn keep_type_params(node: &mut Node, around: &[String]) {
    let written = std::cell::RefCell::new(Vec::new());
    let note = |ty: &TypeAnn| {
        each_name(ty.clone(), &|name| {
            written.borrow_mut().push(name.to_string());
            None
        })
    };
    if !around.is_empty() {
        each_type(&mut node.clone(), &note);
    }
    let (Node::FnDef(function, _), written) = (node, written.into_inner()) else {
        return;
    };
    for name in around.iter().filter(|name| written.contains(name)) {
        if !function.type_params.contains(name) {
            function.type_params.push(name.clone());
        }
    }
}

/// The function `name` with nothing in it.
fn empty(name: String) -> FnDefData {
    FnDefData {
        is_pub: false,
        is_test: false,
        name,
        type_params: Vec::new(),
        params: Vec::new(),
        ret_type: None,
        body: Vec::new(),
        reap_threshold: None,
        attrs: Vec::new(),
    }
}

/// `text` for the reader of the source: each name in it as it is written there.
pub(crate) fn as_written(text: String) -> String {
    if !is_inner(&text) {
        return text;
    }
    let mut parts = text.split(MARK);
    let mut out = parts.next().unwrap_or_default().to_string();
    for part in parts {
        let rest = part.trim_start_matches(|c: char| c.is_ascii_digit());
        if rest.len() == part.len() {
            out.push_str(MARK);
        }
        out.push_str(rest);
    }
    out
}

impl Walk<'_> {
    /// Take the functions of a block out of it.
    pub(super) fn lift(&mut self, statements: &mut Vec<Node>, type_params: &[String]) {
        let ends = statements.first().zip(statements.last());
        let Some(place) = ends.map(|(a, b)| Span::new(a.span().start(), b.span().end())) else {
            return;
        };
        statements.retain_mut(|statement| {
            let Node::FnDef(function, span) = statement else {
                return true;
            };
            if self.unused.contains(&(span.start(), span.end())) {
                **function = empty(std::mem::take(&mut function.name));
            }
            (function.is_pub, function.is_test) = (false, false);
            let types = function.params.iter().map(|param| param.ty.clone());
            let name = as_written(function.name.clone());
            self.seen.push((place, name, types.collect()));
            keep_type_params(statement, type_params);
            self.lifted.push(statement.clone());
            false
        });
    }

    /// Give each function of this block a name of its own.
    pub(super) fn own_functions(&mut self, statements: &mut [Node], scope: &mut Scope) {
        for statement in statements {
            let Node::FnDef(function, _) = statement else {
                continue;
            };
            self.count += 1;
            let name = of(&function.name, self.count);
            scope.renamed.insert(function.name.clone(), name.clone());
            function.name = name;
        }
    }
}
