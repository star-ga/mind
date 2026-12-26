// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2402: a call `f(&mut k)` of a function that gives its parameter a new value, where the caller
//! reads `k` afterwards. `k` keeps its old value there, so the program calculated with another
//! number than the line says. `k = f(&mut k)` takes the new value, and a `k` that nothing reads
//! again loses nothing: both stay.
//!
//! The names that are read later are found from the end of a body to its start. A loop reads in
//! its next pass what its body reads.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::{BTreeMap, BTreeSet};

use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{FnDefData, Literal, Node, Span};

const CODE: &str = "E2402";

/// The functions of a file, each with the names and the places of the parameters that get a new
/// value which the caller does not see.
pub(super) type Changed = BTreeMap<String, Vec<(usize, String)>>;

type Names = BTreeSet<String>;

struct Later<'a> {
    changed: &'a Changed,
    /// What is read behind each loop around the statement, and in its next pass.
    loops: Vec<(Names, Names)>,
    found: Vec<(Span, String)>,
}

/// Refuse such calls in the body of `function`.
pub(super) fn check(
    function: &FnDefData,
    changed: &Changed,
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Pretty>,
) {
    let mut later = Later {
        changed,
        loops: Vec::new(),
        found: Vec::new(),
    };
    later.list(&function.body, &mut Names::new());
    later.found.sort_by_key(|(span, _)| span.start());
    later.found.dedup();
    for (span, message) in later.found {
        errors.push(diag_from_span(src, file, message, span, CODE));
    }
}

/// The name at the start of the place that `&mut place` lends.
fn lent(arg: &Node) -> Option<&str> {
    fn root(place: &Node) -> Option<&str> {
        match place {
            Node::Lit(Literal::Ident(name), _) => Some(name),
            Node::Paren(inner, _) => root(inner),
            Node::FieldAccess { receiver, .. } | Node::IndexAccess { receiver, .. } => {
                root(receiver)
            }
            _ => None,
        }
    }
    match arg {
        Node::Paren(inner, _) => lent(inner),
        Node::Ref {
            mutable: true,
            inner,
            ..
        } => root(inner),
        _ => None,
    }
}

/// The names that `nodes` read, but not those that they declare themselves.
fn reads(nodes: &[&Node]) -> Names {
    let (mut read, mut own) = (Names::new(), Names::new());
    for node in nodes {
        nerve_walk::walk(node, &mut |node| match node {
            Node::Lit(Literal::Ident(name), _) => _ = read.insert(name.clone()),
            Node::Let { name, .. } => _ = own.insert(name.clone()),
            _ => {}
        });
    }
    &read - &own
}

impl Later<'_> {
    /// The statements of a block; `after` holds the names that are read behind it, and gets those
    /// that the block reads.
    fn list(&mut self, stmts: &[Node], after: &mut Names) {
        for stmt in stmts.iter().rev() {
            self.node(stmt, after);
        }
    }

    fn body(&mut self, body: &[Node], head: Option<&Node>, after: &mut Names) {
        let parts: Vec<&Node> = body.iter().chain(head).collect();
        let next = &*after | &reads(&parts);
        self.loops.push((after.clone(), next.clone()));
        let mut inner = next.clone();
        self.list(body, &mut inner);
        if let Some(head) = head {
            self.node(head, &mut next.clone());
        }
        self.loops.pop();
        *after = &next | &inner;
    }

    fn call(&mut self, callee: &str, args: &[Node], span: Span, after: &Names) {
        for (at, param) in self.changed.get(callee).into_iter().flatten() {
            let Some(name) = args.get(*at).and_then(lent) else {
                continue;
            };
            if after.contains(name) {
                let message = format!(
                    "`{callee}` gives its parameter `{param}` a new value, and `{name}` keeps the \
                     old one here; give the new value back and take it at the call, `{name} = \
                     {callee}({name})`"
                );
                self.found.push((span, message));
            }
        }
    }

    fn node(&mut self, node: &Node, after: &mut Names) {
        match node {
            Node::Lit(Literal::Ident(name), _) => _ = after.insert(name.clone()),
            Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
                after.remove(name);
                self.node(value, after);
            }
            Node::Return { value, .. } => {
                *after = Names::new();
                if let Some(value) = value {
                    self.node(value, after);
                }
            }
            Node::Break { .. } => {
                *after = self.loops.last().map_or_else(Names::new, |of| of.0.clone());
            }
            Node::Continue { .. } => {
                *after = self.loops.last().map_or_else(Names::new, |of| of.1.clone());
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let mut other = after.clone();
                self.list(then_branch, after);
                self.list(else_branch.as_deref().unwrap_or_default(), &mut other);
                after.append(&mut other);
                self.node(cond, after);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let behind = after.clone();
                for arm in arms {
                    let mut own = behind.clone();
                    self.node(&arm.body, &mut own);
                    if let Some(guard) = &arm.guard {
                        self.node(guard, &mut own);
                    }
                    after.append(&mut own);
                }
                self.node(scrutinee, after);
            }
            Node::Block { stmts, .. } => self.list(stmts, after),
            Node::Region { body, .. } => self.list(body, after),
            Node::While { cond, body, .. } => self.body(body, Some(cond), after),
            Node::For {
                start, end, body, ..
            } => {
                self.body(body, None, after);
                self.node(end, after);
                self.node(start, after);
            }
            Node::ForEach {
                collection, body, ..
            } => {
                self.body(body, None, after);
                self.node(collection, after);
            }
            // A body of its own; a closure reads what it takes from outside.
            Node::FnDef(..) => {}
            Node::Closure(..) => after.append(&mut reads(&[node])),
            _ => {
                if let Node::Call { callee, args, span } = node {
                    self.call(callee, args, *span, after);
                }
                let mut parts = Vec::new();
                nerve_walk::for_each_child(node, &mut |child| parts.push(child));
                for part in parts.into_iter().rev() {
                    self.node(part, after);
                }
            }
        }
    }
}
