// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2010: a function with the result `bytes` that gives a list of numbers on one way and a text on
//! another one.
//!
//! A list has eight bytes for each element and a text has one, and the caller reads both in one way.
//! 0.10.8 built no function with an early `return` of a list beside a text, and a last `if` or
//! `match` with both kinds ended the program at the first read. A list behind an early `return` of a
//! text, and a `let mut` that holds the one and then the other, ran and stay.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use super::{Pretty, RETURN_TYPE_MISMATCH_CODE, diag_from_span};
use crate::ast::{FnDefData, Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::type_checker::nerve_walk::for_each_child;

/// How each report of this rule begins.
const TWO_KINDS: &str = "this way gives a list of numbers as `bytes`";

/// Is `message` a report of this rule?
#[cfg(feature = "cross-module-imports")]
pub(super) fn is_two_kinds(message: &str) -> bool {
    message.starts_with(TWO_KINDS)
}

#[derive(Clone, Copy, PartialEq)]
enum Held {
    List,
    Text,
}

/// The ends of one function whose kind is seen.
#[derive(Default)]
struct Ends<'a> {
    names: Vec<(&'a str, Option<Held>)>,
    early: Vec<(Held, Span)>,
    last: Vec<(Held, Span)>,
}

impl<'a> Ends<'a> {
    fn held(&self, value: &Node) -> Option<Held> {
        match value {
            Node::Paren(inner, _) => self.held(inner),
            Node::ArrayLit { .. } => Some(Held::List),
            Node::Lit(Literal::Str(_), _) => Some(Held::Text),
            Node::Lit(Literal::Ident(name), _) => {
                let bound = self.names.iter().rev().find(|(of, _)| of == name);
                bound.and_then(|(_, held)| *held)
            }
            _ => None,
        }
    }

    /// The statements of a block; the value of the last one leaves the function where `ends`.
    fn list(&mut self, stmts: &'a [Node], ends: bool) {
        let mark = self.names.len();
        for (at, stmt) in stmts.iter().enumerate() {
            match ends && at + 1 == stmts.len() {
                true => self.end(stmt),
                false => self.visit(stmt),
            }
        }
        self.names.truncate(mark);
    }

    /// The names that `pattern` binds, each with a value that is not seen here.
    fn pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.names.push((name, None)),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|part| self.pattern(part));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.pattern(part));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    fn arm(&mut self, pattern: &'a Pattern, body: &'a Node, ends: bool) {
        let mark = self.names.len();
        self.pattern(pattern);
        self.list(std::slice::from_ref(body), ends);
        self.names.truncate(mark);
    }

    fn end(&mut self, node: &'a Node) {
        match node {
            Node::Return {
                value: Some(value), ..
            } => self.end(value),
            Node::Block { stmts, .. } => self.list(stmts, true),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => {
                self.list(then_branch, true);
                self.list(other, true);
            }
            Node::Match { arms, .. } => {
                (arms.iter()).for_each(|arm| self.arm(&arm.pattern, &arm.body, true));
            }
            _ => match self.held(node) {
                Some(held) => self.last.push((held, node.span())),
                None => self.visit(node),
            },
        }
    }

    fn visit(&mut self, node: &'a Node) {
        match node {
            // Each of them has its own ends.
            Node::FnDef(..) | Node::Closure(..) => {}
            Node::Let {
                name,
                mutable,
                value,
                ..
            } => {
                self.visit(value);
                let held = self.held(value).filter(|_| !mutable);
                self.names.push((name, held));
            }
            Node::LetTuple { names, value, .. } => {
                self.visit(value);
                self.names.extend(names.iter().map(|name| (&**name, None)));
            }
            Node::Return {
                value: Some(value), ..
            } => match self.held(value) {
                Some(held) => self.early.push((held, node.span())),
                None => self.visit(value),
            },
            Node::Block { stmts, .. }
            | Node::Region { body: stmts, .. }
            | Node::While { body: stmts, .. } => self.list(stmts, false),
            Node::For { var, body, .. } | Node::ForEach { var, body, .. } => {
                self.names.push((var, None));
                self.list(body, false);
                self.names.pop();
            }
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.list(then_branch, false);
                self.list(else_branch.as_deref().unwrap_or_default(), false);
            }
            Node::Match { arms, .. } => {
                (arms.iter()).for_each(|arm| self.arm(&arm.pattern, &arm.body, false));
            }
            _ => for_each_child(node, &mut |child| self.visit(child)),
        }
    }

    /// The end that gives a list where the caller can get a text too.
    fn refused(&self) -> Option<Span> {
        let of =
            |ends: &[(Held, Span)], held| ends.iter().find(|end| end.0 == held).map(|end| end.1);
        let text = of(&self.last, Held::Text);
        let early = of(&self.early, Held::List);
        early
            .filter(|_| text.or(of(&self.early, Held::Text)).is_some())
            .or(text.and(of(&self.last, Held::List)))
    }
}

/// The end of `def` that this rule refuses.
fn judge(def: &FnDefData) -> Option<Span> {
    let bytes = matches!(&def.ret_type, Some(TypeAnn::Named(name)) if name == "bytes");
    let mut ends = Ends::default();
    ends.names
        .extend(def.params.iter().map(|param| (&*param.name, None)));
    if bytes {
        ends.list(&def.body, true);
    }
    ends.refused()
}

/// Refuse each function of `module` whose result is a list on one way and a text on another one.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    let mut pending: Vec<&Node> = module.items.iter().collect();
    while let Some(node) = pending.pop() {
        let at = match node {
            Node::FnDef(def, _) => judge(def),
            _ => None,
        };
        if let Some(at) = at {
            let text = format!(
                "{TWO_KINDS}, and another way of this function gives a text: the caller reads both \
                 in one way; write the text on this way too, or give each way a list"
            );
            errs.push(diag_from_span(
                src,
                file,
                text,
                at,
                RETURN_TYPE_MISMATCH_CODE,
            ));
        }
        for_each_child(node, &mut |child| pending.push(child));
    }
}
