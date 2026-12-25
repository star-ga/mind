// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! RFC 0010 Phase J-A: the `region { }` escape fence (`safety::region_escape`).
//!
//! A region frees each allocation it tracks at its exit (record, tuple and
//! enum payload literals, `__mind_alloc`, `*_new` handles). The check refuses
//! each route out: the result (also through an alias, `if`, `match`, a block,
//! a call or method call, a record-typed field or a tuple element), an
//! assignment or store outside the region, a region container that holds a
//! pointer and then leaves, and a `return`. It visits every node, so a region
//! in `if`, `while`, `return` or a call argument is checked too. The analysis
//! is a may-point-to set of bindings (each `let` is its own binding, so a
//! reused name is not mixed up), iterated to a fixed point so a value carried
//! around a loop is seen.

mod dead;
mod elements;
mod facts;
mod parts;
mod replaced;

use std::collections::{BTreeSet, HashMap, HashSet};

use super::Pretty;
use super::nerve_walk::for_each_child;
use crate::ast::{Literal, MatchArm, Node};
use dead::After;
pub(super) use dead::check;
pub(super) use facts::FactsScope;
use facts::{FileFacts, fresh, is_alloc};

const CODE: &str = "safety::region_escape";
/// Passes of the fixed point before the check gives up and refuses (fail closed).
const MAX_PASSES: usize = 64;

/// Keep the first of equal escape diagnostics (a fn body is walked by two passes).
pub(super) fn dedupe(errs: &mut Vec<Pretty>) {
    let mut seen = HashSet::new();
    errs.retain(|d| d.code != CODE || seen.insert((d.message.clone(), format!("{:?}", d.span))));
}

/// What the check says about a region.
enum Escape {
    Refused(&'static str),
    /// An address goes to a name from outside, and no certain read of it is seen.
    Unseen,
}

fn region_escape(
    body: &[Node],
    unread: BTreeSet<String>,
    after: &dyn Fn(&str) -> After,
) -> Option<Escape> {
    let facts = facts::current();
    let mut scan = Scan {
        facts: &facts,
        body,
        unread,
        after,
        flow: BTreeSet::new(),
        alias: BTreeSet::new(),
        scopes: Vec::new(),
        next: 0,
        tails: HashMap::new(),
        tuples: BTreeSet::new(),
        dirty: BTreeSet::new(),
        links: BTreeSet::new(),
        records: BTreeSet::new(),
        settled: BTreeSet::new(),
        leak: false,
        unseen: false,
    };
    // Each pass that does not end the loop adds a binding to `flow` or `alias`, so it ends.
    let mut passes = 0;
    let tail = loop {
        passes += 1;
        if passes > MAX_PASSES {
            return Some(Escape::Refused(
                "region block too complex for the escape check (RFC 0010 §3.2); split the \
                 region or copy the data out as a scalar earlier",
            ));
        }
        let before = (scan.flow.len(), scan.alias.len(), scan.dirty.len());
        scan.scopes.clear();
        scan.next = 0;
        scan.settled.clear();
        body.iter().for_each(|s| {
            scan.stmt(s);
            scan.settle(s);
        });
        scan.share_parts();
        if (scan.flow.len(), scan.alias.len(), scan.dirty.len()) == before {
            break body.last().is_some_and(|t| scan.ptr(t));
        }
    };
    if tail {
        Some(Escape::Refused(
            "region-interior allocation escapes region block (RFC 0010 §3.2); the pointer \
             will be freed at region exit — use a scalar result or copy the data out before \
             the region closes",
        ))
    } else if scan.leak {
        Some(Escape::Refused(
            "region-interior allocation leaves the region block through an assignment, a \
             store or a return (RFC 0010 §3.2); it is freed at region exit — copy the data \
             out as a scalar before the region closes",
        ))
    } else {
        scan.unseen.then_some(Escape::Unseen)
    }
}

/// `true` for a call that gives a bare address: a name that takes it has no part.
fn raw_address(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => raw_address(inner),
        Node::Call { callee, .. } => callee.starts_with("__mind_alloc"),
        _ => false,
    }
}

/// A binding: a declaration inside the region by its number, or a name from outside it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Var {
    Local(usize),
    Outer(String),
}

struct Scan<'f> {
    facts: &'f FileFacts,
    /// The statements of the region under check.
    body: &'f [Node],
    /// Names from outside that nothing reads once the region ended.
    unread: BTreeSet<String>,
    /// Whether a name from outside is read once the region gave it an address.
    after: &'f dyn Fn(&str) -> After,
    /// Bindings that may point at an allocation of the region (only grows).
    flow: BTreeSet<Var>,
    /// Bindings that may name memory made outside the region (only grows).
    alias: BTreeSet<Var>,
    /// Names declared inside the region and still in scope, innermost last.
    scopes: Vec<(String, usize)>,
    /// Number of the next declaration; every pass numbers them in the same order.
    next: usize,
    /// The value of each body's last node, read while that body's names were in scope.
    tails: HashMap<*const Node, bool>,
    /// Bindings declared as a tuple, and their parts that may be an allocation (only grows).
    tuples: BTreeSet<usize>,
    dirty: BTreeSet<(usize, usize)>,
    /// (name, source) of each `let u = t` of a tuple.
    links: BTreeSet<(usize, usize)>,
    /// Record literals of the region's own list, and their fields that are settled by now.
    records: BTreeSet<usize>,
    settled: BTreeSet<(usize, String)>,
    leak: bool,
    unseen: bool,
}

impl Scan<'_> {
    fn resolve(&self, name: &str) -> Var {
        match self.scopes.iter().rev().find(|(n, _)| n == name) {
            Some((_, id)) => Var::Local(*id),
            None => Var::Outer(name.to_string()),
        }
    }

    /// Declare `name` in the current scope; `fresh` when its value is memory made here.
    fn declare(&mut self, name: &str, points: bool, fresh: bool) {
        let var = Var::Local(self.next);
        self.scopes.push((name.to_string(), self.next));
        self.next += 1;
        if !fresh {
            self.alias.insert(var.clone());
        }
        if points {
            self.flow.insert(var);
        }
    }

    fn stmt(&mut self, s: &Node) {
        match s {
            Node::Let { name, value, .. } => {
                self.walk(value);
                let points = self.ptr(value);
                self.note_let(value);
                self.declare(name, points, fresh(value));
            }
            Node::LetTuple { names, value, .. } => {
                self.walk(value);
                let points = self.ptr(value);
                let kept = (0..names.len()).map(|i| points && !self.clean_element(value, i));
                let kept: Vec<bool> = kept.collect();
                names
                    .iter()
                    .zip(kept)
                    .for_each(|(n, p)| self.declare(n, p, false));
            }
            Node::Assign { name, value, .. } => {
                self.walk(value);
                let var = self.resolve(name);
                if let Var::Local(id) = var {
                    self.note_parts(id, value);
                }
                if !fresh(value) {
                    self.alias.insert(var.clone());
                }
                if self.ptr(value) {
                    if let Var::Outer(n) = &var {
                        match self.unread.contains(n) || !raw_address(value) {
                            true => self.leak |= !self.unread.contains(n),
                            false => match (self.after)(n) {
                                After::Never => {}
                                After::Reads => self.leak = true,
                                After::Unseen => self.unseen = true,
                            },
                        }
                    }
                    self.flow.insert(var);
                }
            }
            Node::FieldAssign {
                receiver, value, ..
            }
            | Node::IndexAssign {
                receiver, value, ..
            } => {
                self.walk(s);
                if self.ptr(value) {
                    self.store_into(receiver);
                }
            }
            Node::Return { value: Some(v), .. } => {
                self.walk(v);
                self.leak |= self.ptr(v);
            }
            Node::Call { callee, args, .. } if callee.starts_with("__mind_store") => {
                self.walk(s);
                self.leak |= args.len() >= 2 && self.ptr(&args[1]) && !self.ptr(&args[0]);
            }
            _ => self.walk(s),
        }
    }

    fn block(&mut self, stmts: &[Node]) {
        let mark = self.scopes.len();
        stmts.iter().for_each(|s| self.stmt(s));
        self.note_tail(stmts.last());
        self.scopes.truncate(mark);
    }

    /// Record the value of a body's last node while the body's names are in scope.
    fn note_tail(&mut self, last: Option<&Node>) {
        if let Some(t) = last {
            let points = self.ptr(t);
            self.tails.insert(std::ptr::from_ref(t), points);
        }
    }

    /// The recorded value of a body's last node; a body not yet walked counts as a pointer.
    fn tail_of(&self, last: Option<&Node>) -> bool {
        last.is_some_and(|t| *self.tails.get(&std::ptr::from_ref(t)).unwrap_or(&true))
    }

    fn any_ptr(&self, nodes: &[Node]) -> bool {
        nodes.iter().any(|n| self.ptr(n))
    }

    /// Visit the statements nested in `node` (not into a nested fn or closure body).
    fn walk(&mut self, node: &Node) {
        match node {
            Node::FnDef(..) | Node::Closure(..) => {}
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.block(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.stmt(cond);
                self.block(then_branch);
                if let Some(e) = else_branch {
                    self.block(e);
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.stmt(start);
                self.stmt(end);
                self.loop_body(var, false, body);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.stmt(collection);
                let points = self.ptr(collection);
                self.loop_body(var, points, body);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.stmt(scrutinee);
                let points = self.ptr(scrutinee);
                for MatchArm {
                    pattern,
                    guard,
                    body,
                    ..
                } in arms
                {
                    let mark = self.scopes.len();
                    let names = self.bound_by(pattern, scrutinee, points);
                    names.iter().for_each(|(n, p)| self.declare(n, *p, false));
                    if let Some(g) = guard {
                        self.stmt(g);
                    }
                    self.stmt(body);
                    self.note_tail(Some(body));
                    self.scopes.truncate(mark);
                }
            }
            other => {
                // A `let` in a nested body (a `while` body) ends with that body.
                let mark = self.scopes.len();
                for_each_child(other, &mut |c| self.stmt(c));
                self.scopes.truncate(mark);
            }
        }
    }

    fn loop_body(&mut self, var: &str, points: bool, body: &[Node]) {
        let mark = self.scopes.len();
        self.declare(var, points, false);
        self.block(body);
        self.scopes.truncate(mark);
    }

    /// `true` when the value of `node` may point at an allocation the region tracks.
    // shortcut: facts come from this file only, and a raw pointer kept in an i64
    // (a fn that returns a scalar, a store through a fn, a scalar field, a load)
    // is not followed; upgrade with typed pointers (RFC 0010 Phase J-B).
    fn ptr(&self, node: &Node) -> bool {
        let facts = self.facts;
        match node {
            Node::Lit(Literal::Ident(n), _) => {
                self.flow.contains(&self.resolve(n)) || facts.boxed_variants.contains(n)
            }
            Node::StructLit { .. } | Node::Tuple { .. } => true,
            Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. } => {
                self.any_ptr(elements)
            }
            Node::MapLit { entries, .. } => entries.iter().any(|(k, v)| self.ptr(k) || self.ptr(v)),
            Node::Call { callee, args, .. } => {
                is_alloc(callee)
                    || (facts.boxed_variants.contains(callee) && !args.is_empty())
                    || ((!facts.known || facts.pointer_fns.contains(callee)) && self.any_ptr(args))
            }
            // `x.m(a)` runs `m` or `<type>_m` on (x, a): follow it as that call.
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                is_alloc(method)
                    || ((!facts.known || facts.pointer_methods.contains(method))
                        && (self.ptr(receiver) || self.any_ptr(args)))
            }
            Node::Paren(inner, _)
            | Node::As { expr: inner, .. }
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. }
            | Node::Ref { inner, .. }
            | Node::Try { inner, .. } => self.ptr(inner),
            Node::Binary { left, right, .. } => self.ptr(left) || self.ptr(right),
            Node::Bitwise { left, right, .. } => self.ptr(left) || self.ptr(right),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                // A tuple element `t.0` may be any element; a named field goes by its type.
                let tuple = field.bytes().all(|b| b.is_ascii_digit());
                self.ptr(receiver)
                    && !self.is_settled(receiver, field)
                    && (!facts.known
                        || (tuple && !self.clean_part(node))
                        || facts.pointer_fields.contains(field))
            }
            Node::IndexAccess { receiver, .. } => {
                self.ptr(receiver) && !self.holds_numbers(receiver)
            }
            Node::SliceRange { receiver, .. } => self.ptr(receiver),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                self.tail_of(stmts.last())
            }
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.tail_of(then_branch.last())
                    || else_branch
                        .as_deref()
                        .is_some_and(|e| self.tail_of(e.last()))
            }
            Node::Match { arms, .. } => arms.iter().any(|a| self.tail_of(Some(&a.body))),
            Node::Closure(..) => !self.flow.is_empty(),
            _ => false,
        }
    }
}
