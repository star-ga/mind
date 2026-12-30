// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2402: a call `f(&mut k)` of a function that gives its parameter a new value, where the caller
//! reads `k` afterwards. `k` keeps its old value there, so the program calculated with another
//! number than the line says. `k = f(&mut k)` takes the new value, and a `k` that nothing reads
//! again loses nothing: both stay. So does a read of another field or element of a record or list.
//!
//! The places that are read later are found from the end of a body to its start. It is an error
//! where the call, the change in `f` and the read surely run, and a warning where one of them
//! stands in a branch or in a loop (`diagnostics::judged`).
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeMap;

use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{FnDefData, Literal, Node, Span};
use crate::diagnostics::{Severity, judged, only_warns};
use crate::opt::fold::const_int;

const CODE: &str = "E2402";
/// The one switch of such a call: `true` refuses it where all of that surely runs. Release 0.10
/// builds it with a warning, and `k` has its old value, as `docs/errors.md` says.
const LOST_IS_REFUSED: bool = false;
/// An index that only the run knows: it can be each element.
const ANY: &str = "[?]";

/// A parameter that gets a new value which the caller does not see.
pub(super) struct Lost {
    pub(super) at: usize,
    pub(super) param: String,
    /// The function surely gives it one.
    pub(super) surely: bool,
    /// The function gives the new value back, so the caller could take it: the old one that it reads
    /// is what `docs/errors.md` says, and the call is a warning until 0.11.
    pub(super) given: bool,
}

pub(super) type Changed = BTreeMap<String, Vec<Lost>>;

/// A name with the fields and the indexes behind it.
type Place = Vec<String>;
/// The places that are read later; `true`: surely.
type Reads = BTreeMap<Place, bool>;

struct Later<'a> {
    changed: &'a Changed,
    src: &'a str,
    /// What is read behind each loop around the statement, and in its next pass.
    loops: Vec<(Reads, Reads)>,
    /// The branches and loops around the statement.
    depth: usize,
    /// A first pass of a loop only finds what it reads.
    silent: bool,
    found: Vec<(Span, bool, String)>,
}

/// Judge such calls in the body of `function`.
pub(super) fn check(
    function: &FnDefData,
    changed: &Changed,
    (src, file): (&str, Option<&str>),
    errors: &mut Vec<Pretty>,
) {
    let mut later = Later {
        changed,
        src,
        loops: Vec::new(),
        depth: 0,
        silent: false,
        found: Vec::new(),
    };
    // Behind a statement that can leave the function no call surely runs.
    let line = nerve_walk::straight(&function.body).len();
    let mut after = Reads::new();
    for (at, stmt) in function.body.iter().enumerate().rev() {
        later.depth = usize::from(at >= line);
        later.node(stmt, &mut after);
    }
    later.found.sort_by_key(|(span, ..)| span.start());
    later.found.dedup();
    for (span, sure, message) in later.found {
        let (message, code) = judged(sure, message, CODE);
        let mut found = diag_from_span(src, file, message, span, code);
        if only_warns(code) {
            found.severity = Severity::Warning;
        }
        errors.push(found);
    }
}

/// The place that `node` names, `p.x` or `a[0]`; `None` for every other value.
fn place(node: &Node) -> Option<Place> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(vec![name.clone()]),
        Node::Paren(inner, _) => place(inner),
        Node::FieldAccess {
            receiver, field, ..
        } => behind(receiver, format!(".{field}")),
        Node::IndexAccess {
            receiver, index, ..
        } => behind(receiver, step(index)),
        _ => None,
    }
}

fn step(index: &Node) -> String {
    const_int(index).map_or(ANY.to_string(), |at| format!("[{at}]"))
}

fn behind(receiver: &Node, step: String) -> Option<Place> {
    let mut place = place(receiver)?;
    place.push(step);
    Some(place)
}

/// Can both name one value? The shorter place holds the longer one.
fn meet(a: &Place, b: &Place) -> bool {
    a.iter().zip(b).all(|(a, b)| a == b || a == ANY || b == ANY)
}

/// The place that `&mut place` lends, as the source writes it.
fn lent(arg: &Node) -> Option<(Place, Span)> {
    match arg {
        Node::Paren(inner, _) => lent(inner),
        Node::Ref {
            mutable: true,
            inner,
            ..
        } => Some((place(inner)?, inner.span())),
        _ => None,
    }
}

fn read(place: Place, sure: bool, after: &mut Reads) {
    *after.entry(place).or_default() |= sure;
}

/// `place` gets a new value: what is read of it later is not its old one.
fn written(place: &Place, after: &mut Reads) {
    if !place.iter().any(|step| step == ANY) {
        after.retain(|read, _| !read.starts_with(place));
    }
}

/// What is read behind a branch that ends in `a` or in `b`.
fn either(mut a: Reads, b: Reads) -> Reads {
    let both = |read: &Place, sure: bool| sure && b.get(read) == Some(&true);
    a.iter_mut().for_each(|(at, sure)| *sure = both(at, *sure));
    for at in b.into_keys() {
        a.entry(at).or_insert(false);
    }
    a
}

impl Later<'_> {
    /// The statements of a block; `after` holds what is read behind it, and gets what it reads.
    fn list(&mut self, stmts: &[Node], after: &mut Reads) {
        for stmt in stmts.iter().rev() {
            self.node(stmt, after);
        }
    }

    /// A list that a branch or a loop runs.
    fn branch(&mut self, stmts: &[Node], mut after: Reads) -> Reads {
        self.depth += 1;
        self.list(stmts, &mut after);
        self.depth -= 1;
        after
    }

    /// The body of a loop, with the condition `head` before each pass.
    fn repeated(&mut self, body: &[Node], head: Option<&Node>, after: &mut Reads) {
        let mut next = after.clone();
        // What a pass reads before it writes it is read behind the pass before it too.
        for silent in [true, true, false] {
            let outer = self.silent;
            self.silent = outer || silent;
            self.loops.push((after.clone(), next.clone()));
            let mut pass = self.branch(body, next.clone());
            self.loops.pop();
            self.silent = outer;
            if let Some(head) = head {
                self.depth += 1;
                self.node(head, &mut pass);
                self.depth -= 1;
            }
            next = either(after.clone(), pass);
        }
        *after = next;
    }

    fn call(&mut self, callee: &str, args: &[Node], span: Span, after: &Reads) {
        for lost in self.changed.get(callee).into_iter().flatten() {
            let Some((of, written)) = args.get(lost.at).and_then(lent) else {
                continue;
            };
            let old: Vec<_> = after.iter().filter(|(at, _)| meet(at, &of)).collect();
            if old.is_empty() || self.silent {
                continue;
            }
            // The read of a whole record or list can leave the changed part out.
            let read = old.iter().any(|(at, sure)| **sure && at.len() >= of.len());
            let exact = !of.iter().any(|step| step == ANY);
            let sure = read && exact && lost.surely && !lost.given && self.depth == 0;
            let sure = sure && LOST_IS_REFUSED;
            let name = self
                .src
                .get(written.start()..written.end())
                .unwrap_or(&of[0]);
            let param = &lost.param;
            let message = format!(
                "`{callee}` gives its parameter `{param}` a new value, and `{name}` keeps the old \
                 one, which is read later; let `{callee}` give the new value back, `return {param};`, \
                 and take it at the call, `{name} = {callee}(&mut {name});`, with the type of a \
                 number at its `let`, as in `let mut n: i64 = 5;`"
            );
            self.found.push((span, sure, message));
        }
    }

    fn all(&mut self, nodes: &[&Node], after: &mut Reads) {
        for node in nodes.iter().rev() {
            self.node(node, after);
        }
    }

    /// The indexes in the place `node` are values that it reads.
    fn indexes(&mut self, node: &Node, after: &mut Reads) {
        match node {
            Node::Paren(inner, _)
            | Node::FieldAccess {
                receiver: inner, ..
            } => self.indexes(inner, after),
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.node(index, after);
                self.indexes(receiver, after);
            }
            _ => {}
        }
    }

    fn node(&mut self, node: &Node, after: &mut Reads) {
        if let Some(of) = place(node) {
            read(of, true, after);
            return self.indexes(node, after);
        }
        match node {
            Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
                written(&vec![name.clone()], after);
                self.node(value, after);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                if let Some(of) = behind(receiver, format!(".{field}")) {
                    written(&of, after);
                }
                self.node(value, after);
                self.indexes(receiver, after);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                if let Some(of) = behind(receiver, step(index)) {
                    written(&of, after);
                }
                self.node(value, after);
                self.node(index, after);
                self.indexes(receiver, after);
            }
            // The place is lent and not read; the call itself is judged by `call`.
            Node::Ref { inner, .. } if place(inner).is_some() => self.indexes(inner, after),
            Node::Return { value, .. } => {
                *after = Reads::new();
                if let Some(value) = value {
                    self.node(value, after);
                }
            }
            Node::Break { .. } => {
                *after = self.loops.last().map_or_else(Reads::new, |of| of.0.clone());
            }
            Node::Continue { .. } => {
                *after = self.loops.last().map_or_else(Reads::new, |of| of.1.clone());
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let then = self.branch(then_branch, after.clone());
                let other = self.branch(else_branch.as_deref().unwrap_or_default(), after.clone());
                *after = either(then, other);
                self.node(cond, after);
            }
            Node::Logical { left, right, .. } => {
                let ran = self.branch(std::slice::from_ref(&**right), after.clone());
                *after = either(ran, after.clone());
                self.node(left, after);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let ways = arms.iter().map(|arm| {
                    let mut own = self.branch(std::slice::from_ref(&arm.body), after.clone());
                    if let Some(guard) = &arm.guard {
                        own = self.branch(std::slice::from_ref(guard), own);
                    }
                    own
                });
                let ways: Vec<Reads> = ways.collect();
                if let Some(all) = ways.into_iter().reduce(either) {
                    *after = all;
                }
                self.node(scrutinee, after);
            }
            Node::Block { stmts, .. } => self.list(stmts, after),
            Node::Region { body, .. } => self.list(body, after),
            Node::While { cond, body, .. } => self.repeated(body, Some(cond), after),
            Node::For {
                start, end, body, ..
            } => {
                self.repeated(body, None, after);
                self.all(&[start, end], after);
            }
            Node::ForEach {
                collection, body, ..
            } => {
                self.repeated(body, None, after);
                self.node(collection, after);
            }
            // A body of its own; a closure reads what it takes from outside.
            Node::FnDef(..) => {}
            Node::Closure(data, _) => {
                let ran = self.branch(&data.body, after.clone());
                *after = either(ran, after.clone());
            }
            // The length of a list does not read its elements.
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if matches!(method.as_str(), "len" | "length") && args.is_empty() => {
                self.indexes(receiver, after);
            }
            _ => {
                if let Node::Call { callee, args, span } = node {
                    self.call(callee, args, *span, after);
                }
                let mut parts = Vec::new();
                nerve_walk::for_each_child(node, &mut |child| parts.push(child));
                self.all(&parts, after);
            }
        }
    }
}
