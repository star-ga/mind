// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Fail-closed gate: an enum value returned where a bare scalar is declared.
//!
//! An enum with a value in a variant is a heap record, so its value is an address. A function
//! declared `-> i64` (or another bare scalar) that returns one gave the caller that address as
//! a number: `divide(5, 0)` returning `Res::Err(0)` answered `369049072`. The type checker has
//! no unification of the declared return with the body, so it compiled.
//!
//! What is known to be such a value: the constructor `E::V`, a call of a function declared to
//! return the enum, and a name that holds one (a parameter or `let` written with the enum type,
//! or a `let` of one of these). Everything else is left alone: a module with no enum of this
//! kind is not walked, and a fieldless enum is a plain number.

use std::collections::{BTreeMap, BTreeSet};

use super::{PHASE, declarations};
use crate::ast::{FnDefData, Module, Node, Pattern, Span as AstSpan, TypeAnn};
use crate::diagnostics::{Diagnostic, Span};

const CODE: &str = "lower::enum_handle_in_scalar_return";

const HELP: &str = "a function returning a bare scalar must not return an enum value on any path: \
     an enum value with a payload is a heap-record handle (an i64 address), so returning it where \
     a scalar is declared leaks a pointer. Declare the return type as the enum, or `match` the \
     enum to a scalar before returning.";

/// A declared return type that is a bare scalar. A `Named` (struct or enum) return, a tensor
/// or a slice is none and is never flagged.
fn is_bare_scalar_ann(ty: &TypeAnn) -> bool {
    matches!(
        ty,
        TypeAnn::ScalarI64
            | TypeAnn::ScalarI32
            | TypeAnn::ScalarU32
            | TypeAnn::ScalarF64
            | TypeAnn::ScalarF32
            | TypeAnn::ScalarBool
    )
}

/// The names of one scope that hold an enum value.
type Held = BTreeSet<String>;

struct Gate<'a> {
    /// The enums with a value in a variant.
    boxed: BTreeSet<&'a str>,
    /// Their variants as `E::V`: `true` for one with a payload.
    ctors: BTreeMap<String, bool>,
    /// The functions whose every declaration returns one of these enums.
    makers: BTreeSet<&'a str>,
    src: &'a str,
    file: Option<&'a str>,
    out: Vec<Diagnostic>,
}

/// Flag a function with a bare-scalar declared return that returns an enum value on any path
/// (`Node::Return` value, or the tail of the body, an if-branch, a match arm or a block).
pub fn check_enum_handle_scalar_return(
    module: &Module,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    let mut gate = Gate {
        boxed: BTreeSet::new(),
        ctors: BTreeMap::new(),
        makers: BTreeSet::new(),
        src,
        file,
        out: Vec::new(),
    };
    for item in declarations(&module.items) {
        let Node::EnumDef { name, variants, .. } = item else {
            continue;
        };
        if variants.iter().all(|v| v.payload.is_empty()) {
            continue;
        }
        gate.boxed.insert(name);
        let ctors = variants.iter().map(|v| {
            let path = format!("{name}::{}", v.name);
            (path, !v.payload.is_empty())
        });
        gate.ctors.extend(ctors);
    }
    if gate.boxed.is_empty() {
        return gate.out;
    }
    let fns: Vec<&FnDefData> = declarations(&module.items)
        .into_iter()
        .filter_map(|item| match item {
            Node::FnDef(fd, _) => Some(&**fd),
            _ => None,
        })
        .collect();
    let mut others = BTreeSet::new();
    for fd in &fns {
        match fd.ret_type.as_ref().is_some_and(|ty| gate.is_enum(ty)) {
            true => gate.makers.insert(&fd.name),
            false => others.insert(fd.name.as_str()),
        };
    }
    gate.makers.retain(|name| !others.contains(name));
    for fd in &fns {
        if !fd.ret_type.as_ref().is_some_and(is_bare_scalar_ann) {
            continue;
        }
        let params = fd.params.iter().filter(|p| gate.is_enum(&p.ty));
        let mut held: Held = params.map(|p| p.name.clone()).collect();
        gate.stmts(&fd.body, &mut held);
        gate.tail_of_block(&fd.body, &held);
    }
    gate.out
}

impl Gate<'_> {
    fn is_enum(&self, ty: &TypeAnn) -> bool {
        matches!(ty, TypeAnn::Named(name) if self.boxed.contains(name.as_str()))
    }

    /// Is `node` an enum value: a constructor, a call of a maker or a name that holds one?
    fn is_handle(&self, node: &Node, held: &Held) -> bool {
        match node {
            Node::Lit(crate::ast::Literal::Ident(name), _) => {
                held.contains(name) || self.ctors.get(&name.replacen('.', "::", 1)) == Some(&false)
            }
            Node::Call { callee, .. } => {
                self.ctors.contains_key(callee) || self.makers.contains(callee.as_str())
            }
            Node::Paren(inner, _) => self.is_handle(inner, held),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let last = |b: &[Node]| b.last().is_some_and(|t| self.is_handle(t, held));
                last(then_branch) || else_branch.as_deref().is_some_and(last)
            }
            Node::Match { arms, .. } => arms.iter().any(|a| self.is_handle(&a.body, held)),
            Node::Block { stmts, .. } => stmts.last().is_some_and(|t| self.is_handle(t, held)),
            _ => false,
        }
    }

    /// What a statement does to the names of its own scope.
    fn bind(&self, node: &Node, held: &mut Held) {
        match node {
            Node::Let {
                name, ann, value, ..
            } => {
                let written = ann.as_ref().is_some_and(|ty| self.is_enum(ty));
                match written || self.is_handle(value, held) {
                    true => held.insert(name.clone()),
                    false => held.remove(name),
                };
            }
            Node::LetTuple { names, .. } => held.retain(|name| !names.contains(name)),
            Node::Assign { name, value, .. } if self.is_handle(value, held) => {
                held.insert(name.clone());
            }
            _ => {}
        }
    }

    /// Walk a statement list for its `return`s, each in the scope it stands in.
    fn stmts(&mut self, list: &[Node], held: &mut Held) {
        for stmt in list {
            self.visit(stmt, held);
            self.bind(stmt, held);
        }
    }

    fn scope(&mut self, list: &[Node], held: &Held) {
        self.stmts(list, &mut held.clone());
    }

    /// Every explicit `return E`, at every depth. A function or closure in the body returns
    /// for itself: `node_children_ref` stops there.
    fn visit(&mut self, node: &Node, held: &Held) {
        match node {
            Node::Return { value: Some(v), .. } => {
                self.leaves(v, held);
                self.visit(v, held);
            }
            Node::Block { stmts, .. } => self.scope(stmts, held),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.scope(body, held),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.visit(cond, held);
                self.scope(then_branch, held);
                if let Some(branch) = else_branch {
                    self.scope(branch, held);
                }
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.visit(cond, held);
                self.scope(body, held);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.visit(start, held);
                self.visit(end, held);
                let mut inner = held.clone();
                inner.remove(var);
                self.stmts(body, &mut inner);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.visit(collection, held);
                let mut inner = held.clone();
                inner.remove(var);
                self.stmts(body, &mut inner);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.visit(scrutinee, held);
                for arm in arms {
                    let inner = without(held, &arm.pattern);
                    if let Some(guard) = &arm.guard {
                        self.visit(guard, &inner);
                    }
                    self.visit(&arm.body, &inner);
                }
            }
            _ => {
                for child in crate::eval::closures::node_children_ref(node) {
                    self.visit(child, held);
                }
            }
        }
    }

    /// The value of a block is its last statement, in the scope of the ones before it.
    fn tail_of_block(&mut self, list: &[Node], held: &Held) {
        let Some((last, before)) = list.split_last() else {
            return;
        };
        let mut inner = held.clone();
        for stmt in before {
            self.bind(stmt, &mut inner);
        }
        self.leaves(last, &inner);
    }

    /// Walk only the return positions of `node` (an enum value in argument or `let` position
    /// is right) and flag each enum value that stands in one.
    fn leaves(&mut self, node: &Node, held: &Held) {
        match node {
            Node::Call { callee, span, .. } if self.is_handle(node, held) => {
                let what = match self.ctors.contains_key(callee) {
                    true => format!("the enum constructor `{callee}`"),
                    false => format!("the enum value of `{callee}(..)`"),
                };
                self.flag(&what, *span);
            }
            Node::Lit(crate::ast::Literal::Ident(name), span) if self.is_handle(node, held) => {
                self.flag(&format!("the enum value `{name}`"), *span);
            }
            Node::Paren(inner, _) => self.leaves(inner, held),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.tail_of_block(then_branch, held);
                if let Some(branch) = else_branch {
                    self.tail_of_block(branch, held);
                }
            }
            Node::Match { arms, .. } => {
                for arm in arms {
                    self.leaves(&arm.body, &without(held, &arm.pattern));
                }
            }
            Node::Block { stmts, .. } => self.tail_of_block(stmts, held),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.tail_of_block(body, held),
            _ => {}
        }
    }

    fn flag(&mut self, what: &str, span: AstSpan) {
        let message = format!(
            "function with a bare-scalar return returns {what} (a heap-record handle) on this \
             path; returning it as a scalar leaks a pointer; declare the return type as the enum \
             or match it to a scalar first"
        );
        let span = Span::from_offsets(self.src, span.start(), span.end(), self.file);
        let report = Diagnostic::error(PHASE, CODE, message);
        self.out.push(report.with_span(span).with_help(HELP));
    }
}

/// `held` without the names that `pattern` binds anew.
fn without(held: &Held, pattern: &Pattern) -> Held {
    let mut inner = held.clone();
    let mut pending = vec![pattern];
    while let Some(pattern) = pending.pop() {
        match pattern {
            Pattern::Ident(name) => {
                inner.remove(name);
            }
            Pattern::EnumVariant { args, .. } => pending.extend(args.iter()),
            Pattern::Tuple(parts) => pending.extend(parts.iter()),
            Pattern::EnumStruct { fields, .. } => {
                pending.extend(fields.iter().map(|(_, p)| p));
            }
            _ => {}
        }
    }
    inner
}
