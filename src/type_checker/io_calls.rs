// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The signature `(value) -> unit` of the four write functions of the `io` module (see
//! `resolve::io_calls`), checked at every call: another number of values is E2007 (`print` takes
//! more than one, as its statement does), and a result in a place that expects another type than
//! unit is E2001.
//!
//! The type inference has no type `unit`, so this walk carries what each position asks for,
//! and which names hold the result of such a call.

use std::collections::HashSet;

use super::nerve_walk::for_each_child;
use super::slice_abi::{call_signature, resolve_fully};
use super::{Pretty, TYPE_ERR_CODE, diag_from_span};
use crate::ast::{FnDefData, Literal, Node, Pattern, Span, TypeAnn};

/// A call with another number of values than the signature has.
const IO_ARITY_CODE: &str = "E2007";

struct Uses<'a> {
    calls: &'a HashSet<Span>,
    src: &'a str,
    file: Option<&'a str>,
    errs: &'a mut Vec<Pretty>,
    /// The function around the node has a result other than unit.
    returns: bool,
    /// The names in scope, the innermost last, and whether each holds the unit of a call.
    names: Vec<(&'a str, bool)>,
}

/// Check `calls`, the calls of the write functions in the body of `fd`.
pub(super) fn check(
    fd: &FnDefData,
    calls: &HashSet<Span>,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    if calls.is_empty() {
        return;
    }
    let returns = fd.ret_type.as_ref().is_some_and(|ty| !is_unit(ty));
    let mut uses = Uses {
        calls,
        src,
        file,
        errs,
        returns,
        names: Vec::new(),
    };
    uses.block(&fd.body, returns);
}

/// Whether `ty` is unit, also through an alias.
pub(crate) fn is_unit(ty: &TypeAnn) -> bool {
    match resolve_fully(ty) {
        TypeAnn::Tuple { elements } => elements.is_empty(),
        TypeAnn::Named(name) => name == "()" || name == "unit",
        _ => false,
    }
}

/// Whether control never goes on behind `node`, by the text alone ("Statement types").
fn diverges(node: &Node) -> bool {
    let one_does = |stmts: &[Node]| stmts.iter().any(diverges);
    match node {
        Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => true,
        Node::Paren(inner, _) => diverges(inner),
        Node::Block { stmts, .. } => one_does(stmts),
        Node::Region { body, .. } => one_does(body),
        Node::If {
            then_branch,
            else_branch: Some(else_branch),
            ..
        } => one_does(then_branch) && one_does(else_branch),
        Node::Match { arms, .. } => !arms.is_empty() && arms.iter().all(|arm| diverges(&arm.body)),
        // The parser writes `loop` as a `while` whose condition has the place of the loop.
        Node::While { cond, body, span } => {
            matches!(**cond, Node::Lit(Literal::Int(1), at) if at == *span)
                && !body.iter().any(breaks)
        }
        _ => false,
    }
}

/// Whether `node` holds a `break` of the loop around it.
fn breaks(node: &Node) -> bool {
    match node {
        Node::Break { .. } => true,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. } | Node::FnDef(..) => false,
        _ => {
            let mut found = false;
            for_each_child(node, &mut |child| found = found || breaks(child));
            found
        }
    }
}

impl<'a> Uses<'a> {
    fn error(&mut self, message: String, span: Span, code: &'static str) {
        let error = diag_from_span(self.src, self.file, message, span, code);
        self.errs.push(error);
    }

    fn holds_unit(&self, name: &str) -> bool {
        let inner = self.names.iter().rev().find(|(known, _)| *known == name);
        inner.is_some_and(|(_, unit)| *unit)
    }

    fn bind(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.names.push((name, false)),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|part| self.bind(part));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.bind(part));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// The statements of a block; `used`: something takes the value of the block and expects
    /// another type than unit. The value is the one of the last statement that binds nothing,
    /// as the lowering picks it; a block that diverges has none. Returns whether it is unit.
    fn block(&mut self, stmts: &'a [Node], used: bool) -> bool {
        let binds = |n: &Node| {
            matches!(
                n,
                Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. }
            )
        };
        let tail = stmts.iter().rposition(|n| !binds(n));
        let tail = tail.filter(|_| !stmts.iter().any(diverges));
        let outer = self.names.len();
        let mut unit = false;
        for (at, stmt) in stmts.iter().enumerate() {
            let last = tail == Some(at);
            unit |= self.node(stmt, used && last) && last;
        }
        self.names.truncate(outer);
        unit
    }

    /// Walk `node`; `used`: its place expects another type than unit. Returns whether its
    /// value is the unit of one of the calls, directly or by a name.
    fn node(&mut self, node: &'a Node, used: bool) -> bool {
        match node {
            Node::Call { callee, args, span } if self.calls.contains(span) => {
                for arg in args {
                    self.node(arg, true);
                }
                if args.is_empty() || args.len() > 1 && callee != "print" {
                    let got = args.len();
                    let message = format!("function `{callee}` expects 1 argument(s); got {got}");
                    self.error(message, *span, IO_ARITY_CODE);
                    return false;
                }
                if used {
                    let message =
                        format!("type mismatch: `{callee}` returns unit, but a value is used here");
                    self.error(message, *span, TYPE_ERR_CODE);
                }
                true
            }
            Node::Call { callee, args, span } => {
                let types = call_signature(callee, *span).map_or_else(Vec::new, |found| found.0);
                for (at, arg) in args.iter().enumerate() {
                    self.node(arg, !types.get(at).is_some_and(is_unit));
                }
                false
            }
            Node::Lit(Literal::Ident(name), span) => {
                let unit = self.holds_unit(name);
                if unit && used {
                    let message =
                        format!("type mismatch: `{name}` is unit, but a value is used here");
                    self.error(message, *span, TYPE_ERR_CODE);
                }
                unit
            }
            Node::Paren(inner, _) => self.node(inner, used),
            Node::Block { stmts, .. } => self.block(stmts, used),
            Node::Region { body, .. } => self.block(body, used),
            Node::While { cond, body, .. } => {
                self.node(cond, true);
                self.block(body, false);
                false
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, true);
                self.node(end, true);
                self.names.push((var, false));
                self.block(body, false);
                self.names.pop();
                false
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, true);
                self.names.push((var, false));
                self.block(body, false);
                self.names.pop();
                false
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, true);
                let unit = self.block(then_branch, used);
                let other = else_branch.as_ref().is_some_and(|b| self.block(b, used));
                unit || other
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, true);
                let outer = self.names.len();
                let mut unit = false;
                for arm in arms {
                    self.bind(&arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.node(guard, true);
                    }
                    unit |= self.node(&arm.body, used);
                    self.names.truncate(outer);
                }
                unit
            }
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.node(value, self.returns);
                }
                false
            }
            // `let u = println(..)` is legal; `u` is unit then.
            Node::Let {
                name, ann, value, ..
            } => {
                let typed = ann.as_ref().is_some_and(|ty| !is_unit(ty));
                let unit = self.node(value, typed);
                self.names.push((name, unit && !typed));
                false
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value, true);
                self.names.extend(names.iter().map(|n| (n.as_str(), false)));
                false
            }
            Node::Assign { name, value, .. } => {
                self.node(value, !self.holds_unit(name));
                false
            }
            // A nested function is checked with its own calls.
            Node::FnDef(..) => false,
            other => {
                for_each_child(other, &mut |child| {
                    self.node(child, true);
                });
                false
            }
        }
    }
}
