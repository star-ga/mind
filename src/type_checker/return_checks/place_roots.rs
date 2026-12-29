// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2402: an assignment changes a name that `let mut` binds.
//!
//! A place is a name with a chain of index and field accesses behind it, and the name is its root. A
//! `let` without `mut`, a parameter, the variable of a `for` and a name of a pattern are no roots:
//! such a store gives the value that the line says, so this release warns (`not_mutable`) and
//! release 0.11 refuses it. The name pass refuses a store into a constant. A parameter behind `&`
//! or `&mut` has rules of its own, and so has a name that a closure takes from outside.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use super::{Pretty, diag_from_span};
use crate::ast::{FnDefData, Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{NOT_MUTABLE_CODE, Severity};
use crate::parser::is_part_name;
use crate::type_checker::nerve_walk::for_each_child;

const CODE: &str = "E2402";
/// How each report of this rule begins.
const CHANGE: &str = "cannot assign to";

/// Is `message` a report of this rule?
#[cfg(feature = "cross-module-imports")]
pub(super) fn is_change(message: &str) -> bool {
    message.starts_with(CHANGE)
}

/// What binds a name.
#[derive(Clone, Copy, PartialEq)]
enum By<'a> {
    /// `let mut`, or a name with a rule of its own.
    Free,
    Let,
    Param,
    Loop,
    Pattern,
    /// The parser, for a part of a compound store: the name at the start of that part.
    Part(Option<&'a str>),
}

struct Roots<'a> {
    names: Vec<(&'a str, By<'a>)>,
    found: Vec<(Span, String)>,
}

/// The name at the start of the chain `place`.
fn root(place: &Node) -> Option<&str> {
    match place {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) => root(inner),
        Node::IndexAccess { receiver, .. } | Node::FieldAccess { receiver, .. } => root(receiver),
        _ => None,
    }
}

impl<'a> Roots<'a> {
    fn pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.names.push((name, By::Pattern)),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|part| self.pattern(part));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.pattern(part));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    fn list(&mut self, stmts: &'a [Node]) {
        let mark = self.names.len();
        stmts.iter().for_each(|stmt| self.visit(stmt));
        self.names.truncate(mark);
    }

    fn function(&mut self, def: &'a FnDefData) {
        let outer = std::mem::take(&mut self.names);
        for param in &def.params {
            let borrowed = matches!(param.ty, TypeAnn::Ref { .. } | TypeAnn::Slice { .. });
            let by = if borrowed { By::Free } else { By::Param };
            self.names.push((&param.name, by));
        }
        self.list(&def.body);
        self.names = outer;
    }

    /// Record the assignment `span` to a place of the root `name`; `whole`: to the name itself.
    fn store(&mut self, name: &str, whole: bool, span: Span) {
        let bound = self.names.iter().rev().find(|(of, _)| *of == name);
        let bound = bound.map(|(_, by)| *by);
        let what = match bound {
            Some(By::Part(of)) => {
                return of.into_iter().for_each(|of| self.store(of, whole, span));
            }
            Some(By::Let) => format!(
                "a `let` without `mut` binds it; write `let mut {name}` where it is bound"
            ),
            Some(By::Param) if whole => {
                "it is a parameter; bind a name to its value, `let mut b = a;`, and change that one"
                    .to_string()
            }
            Some(By::Loop) => {
                "it is the variable of a `for`; bind another name in the body, `let mut j = i;`, or \
                 count with a `while`"
                    .to_string()
            }
            Some(By::Pattern) => {
                "a pattern binds it; bind a name to its value, `let mut b = a;`, and change that \
                 one"
                .to_string()
            }
            _ => return,
        };
        let place = if whole { "" } else { "a part of " };
        let text = format!("{CHANGE} {place}`{name}`: {what}; release 0.11 refuses it ({CODE})");
        self.found.push((span, text));
    }

    fn visit(&mut self, node: &'a Node) {
        match node {
            Node::FnDef(def, _) => self.function(def),
            Node::Let {
                name,
                mutable,
                value,
                ..
            } => {
                self.visit(value);
                let by = match mutable {
                    true => By::Free,
                    false if is_part_name(name) => By::Part(root(value)),
                    false => By::Let,
                };
                self.names.push((name, by));
            }
            Node::LetTuple {
                names,
                mutable,
                value,
                ..
            } => {
                self.visit(value);
                let by = if *mutable { By::Free } else { By::Let };
                self.names.extend(names.iter().map(|name| (&**name, by)));
            }
            Node::Assign { name, value, span } => {
                self.visit(value);
                // A call that changes its receiver is written as an assignment with its own place.
                // So is `a += 2`, whose value is the operator.
                let compound = matches!(**value, Node::Binary { .. } | Node::Bitwise { .. });
                if name != "_" && (value.span() != *span || compound) {
                    self.store(name, true, *span);
                }
            }
            Node::IndexAssign { receiver, .. } | Node::FieldAssign { receiver, .. } => {
                for_each_child(node, &mut |child| self.visit(child));
                if let Some(name) = root(receiver) {
                    self.store(name, false, node.span());
                }
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.visit(cond);
                self.list(then_branch);
                self.list(else_branch.as_deref().unwrap_or_default());
            }
            Node::While { cond, body, .. } => {
                self.visit(cond);
                self.list(body);
            }
            Node::For { var, body, .. } | Node::ForEach { var, body, .. } => {
                let mark = self.names.len();
                self.names.push((var, By::Loop));
                self.list(body);
                self.names.truncate(mark);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.visit(scrutinee);
                for arm in arms {
                    let mark = self.names.len();
                    self.pattern(&arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.visit(guard);
                    }
                    self.visit(&arm.body);
                    self.names.truncate(mark);
                }
            }
            Node::Closure(data, _) => {
                // A name that the closure takes from outside has a rule of its own.
                let taken = data.captures.iter().map(|name| (&**name, By::Free));
                let outer = std::mem::replace(&mut self.names, taken.collect());
                let params = data.params.iter();
                self.names.extend(params.map(|p| (&*p.name, By::Param)));
                self.list(&data.body);
                self.names = outer;
            }
            _ => for_each_child(node, &mut |child| self.visit(child)),
        }
    }
}

/// Warn at each assignment of `module` to a place whose root is not mutable.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    let mut roots = Roots {
        names: Vec::new(),
        found: Vec::new(),
    };
    module.items.iter().for_each(|item| roots.visit(item));
    for (span, text) in roots.found {
        let mut warning = diag_from_span(src, file, text, span, NOT_MUTABLE_CODE);
        warning.severity = Severity::Warning;
        errs.push(warning);
    }
}
