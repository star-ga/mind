// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Three reports that are errors only where the use that makes the program wrong is seen, and
//! warnings else: a list of a narrow integer type in a place of a list of a wider one, which is
//! right while the wider name is only read, a value that is a list in one arm and a number in
//! another, which is right while it is not read as a list, and the address of raw memory in a
//! name of a list type, which is right while nothing reads the name. The functions that write are known only
//! when all are read, so the reports are judged after the bodies.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::BTreeSet;

use super::types::{self, Ty};
use crate::ast::{FnDefData, Node, Pattern, Span};
use crate::diagnostics::{Diagnostic, Severity, Span as Place, VALUE_CHANGE_CODE};
use crate::type_checker::nerve_walk::walk;

/// Which report waits, and so which use keeps it an error.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Report {
    /// A narrow list in a wider place: a write through the wider name.
    Wider,
    /// A list or a number: a read of the value as a list.
    Mixed,
    /// The address of raw memory in a list name: each use of the name.
    Raw,
}

thread_local! {
    /// The value and the message of each report that is still to judge.
    static TO_JUDGE: RefCell<Vec<(Report, Span, String)>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn note(report: Report, value: Span, message: &str) {
    TO_JUDGE.with(|all| all.borrow_mut().push((report, value, message.to_string())));
}

fn name_of(node: &Node) -> Option<&str> {
    match node {
        Node::Lit(crate::ast::Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) => name_of(inner),
        Node::IndexAccess { receiver, .. } => name_of(receiver),
        _ => None,
    }
}

/// Each function of `items`, also of a block, with its place in the source.
fn functions<'a>(items: &'a [Node], out: &mut Vec<(&'a FnDefData, Span)>) {
    for item in items {
        match item {
            Node::FnDef(fd, span) => out.push((fd, *span)),
            Node::Block { stmts, .. } => functions(stmts, out),
            _ => {}
        }
    }
}

/// The parameters that a function writes, or hands on to one that writes.
type Writers = BTreeSet<(String, usize)>;

/// Does the function bind `name` more than one time (a parameter, a `let`, a loop or a pattern)?
/// Then a write through the name does not say which binding it means.
fn rebound(fd: &FnDefData, name: &str) -> bool {
    let mut count = fd.params.iter().filter(|param| param.name == name).count();
    for stmt in &fd.body {
        walk(stmt, &mut |node| match node {
            Node::Let { name: of, .. } => count += usize::from(of == name),
            Node::LetTuple { names, .. } => count += names.iter().filter(|of| *of == name).count(),
            Node::For { var, .. } | Node::ForEach { var, .. } => count += usize::from(var == name),
            Node::Match { arms, .. } => {
                for arm in arms {
                    types::pattern(&arm.pattern, Ty::Unknown, &mut |leaf, _| {
                        count += usize::from(matches!(leaf, Pattern::Ident(of) if of == name));
                    });
                }
            }
            _ => {}
        });
    }
    count > 1
}

fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => bare(inner),
        other => other,
    }
}

/// Whether `fd` writes through the value that `target` picks, itself or through a name or a call
/// that takes it.
fn writes(
    fd: &FnDefData,
    target: &dyn Fn(&Node) -> bool,
    writers: &Writers,
    seen: &mut BTreeSet<String>,
) -> bool {
    let (mut found, mut others) = (false, Vec::new());
    for stmt in &fd.body {
        walk(stmt, &mut |node| match node {
            Node::IndexAssign { receiver, .. } => found |= target(receiver),
            Node::MethodCall {
                receiver, method, ..
            } => found |= matches!(method.as_str(), "push" | "set") && target(receiver),
            Node::Call { callee, args, .. } => {
                let append = matches!(callee.as_str(), "vec_push" | "vec_set");
                found |= append && args.first().is_some_and(target);
                for (at, arg) in args.iter().enumerate() {
                    found |= target(arg) && writers.contains(&(callee.clone(), at));
                }
            }
            Node::Let {
                name: other, value, ..
            }
            | Node::Assign {
                name: other, value, ..
            } if target(value) => others.push(other.clone()),
            _ => {}
        });
    }
    found
        || others
            .iter()
            .any(|other| writes_name(fd, other, writers, seen))
}

/// [`writes`] for the one binding of `name`; `false` when that is not certain.
fn writes_name(fd: &FnDefData, name: &str, writers: &Writers, seen: &mut BTreeSet<String>) -> bool {
    if rebound(fd, name) || !seen.insert(name.to_string()) {
        return false;
    }
    writes(fd, &|node| name_of(node) == Some(name), writers, seen)
}

fn writers(all: &[(&FnDefData, Span)]) -> Writers {
    let mut known = Writers::new();
    loop {
        let before = known.len();
        for (fd, _) in all {
            for (at, param) in fd.params.iter().enumerate() {
                if writes_name(fd, &param.name, &known, &mut BTreeSet::new()) {
                    known.insert((fd.name.clone(), at));
                }
            }
        }
        if known.len() == before {
            return known;
        }
    }
}

/// Where a value goes that no name of its own holds.
enum Held {
    Field(String),
    Element,
}

/// Whether some function of the program writes through what `held` names.
fn written_in_place(held: &Held, all: &[(&FnDefData, Span)], known: &Writers) -> bool {
    let target = |node: &Node| match (held, bare(node)) {
        (Held::Field(of), Node::FieldAccess { field, .. }) => of == field,
        (Held::Element, Node::IndexAccess { .. }) => true,
        _ => false,
    };
    all.iter()
        .any(|(fd, _)| writes(fd, &target, known, &mut BTreeSet::new()))
}

/// Whether a write through the wider name of the value at `value` is seen.
fn written(value: Span, all: &[(&FnDefData, Span)], known: &Writers) -> bool {
    let holds = |span: &Span| span.start() <= value.start() && value.end() <= span.end();
    let (mut found, mut held) = (false, Vec::new());
    for (fd, _) in all.iter().filter(|(_, span)| holds(span)) {
        for stmt in &fd.body {
            walk(stmt, &mut |node| match node {
                Node::Call { callee, args, .. } => {
                    for (at, arg) in args.iter().enumerate() {
                        found |= arg.span() == value && known.contains(&(callee.clone(), at));
                    }
                }
                Node::Let {
                    name, value: of, ..
                }
                | Node::Assign {
                    name, value: of, ..
                } if of.span() == value => {
                    found |= writes_name(fd, name, known, &mut BTreeSet::new());
                }
                Node::StructLit { fields, .. } => {
                    let of = fields.iter().filter(|field| field.value.span() == value);
                    held.extend(of.map(|field| Held::Field(field.name.clone())));
                }
                Node::FieldAssign {
                    field, value: of, ..
                } if of.span() == value => held.push(Held::Field(field.clone())),
                Node::ArrayLit { elements, .. } if elements.iter().any(|e| e.span() == value) => {
                    held.push(Held::Element);
                }
                Node::MethodCall { method, args, .. }
                    if matches!(method.as_str(), "push" | "set")
                        && args.iter().any(|arg| arg.span() == value) =>
                {
                    held.push(Held::Element);
                }
                Node::IndexAssign { value: of, .. } if of.span() == value => {
                    held.push(Held::Element);
                }
                _ => {}
            });
        }
    }
    found || held.iter().any(|held| written_in_place(held, all, known))
}

/// Whether `body` reads the value of the name `name` as a list, itself or through another name.
fn listed(body: &[Node], name: &str, seen: &mut BTreeSet<String>) -> bool {
    if !seen.insert(name.to_string()) {
        return false;
    }
    let (mut found, mut others) = (false, Vec::new());
    let same = |node: &Node| name_of(node) == Some(name);
    for stmt in body {
        walk(stmt, &mut |node| match node {
            Node::IndexAccess { receiver, .. }
            | Node::IndexAssign { receiver, .. }
            | Node::MethodCall { receiver, .. } => found |= same(receiver),
            Node::ForEach { collection, .. } => found |= same(collection),
            Node::FieldAccess { receiver, .. } => found |= same(receiver),
            Node::Let {
                name: other, value, ..
            }
            | Node::Assign {
                name: other, value, ..
            } if same(value) => others.push(other.clone()),
            _ => {}
        });
    }
    found || others.iter().any(|other| listed(body, other, seen))
}

/// Whether the name that takes the value at `value` is read as a list.
fn read_as_list(value: Span, all: &[(&FnDefData, Span)]) -> bool {
    let holds = |span: &Span| span.start() <= value.start() && value.end() <= span.end();
    let mut found = false;
    for (fd, _) in all.iter().filter(|(_, span)| holds(span)) {
        for stmt in &fd.body {
            walk(stmt, &mut |node| {
                if let Node::Let {
                    name, value: of, ..
                } = node
                {
                    if of.span() == value {
                        found |= listed(&fd.body, name, &mut BTreeSet::new());
                    }
                }
            });
        }
    }
    found
}

/// Whether the name that takes the value at `value` stands anywhere else in its function.
fn used(value: Span, all: &[(&FnDefData, Span)]) -> bool {
    let holds = |span: &Span| span.start() <= value.start() && value.end() <= span.end();
    let mut found = false;
    for (fd, _) in all.iter().filter(|(_, span)| holds(span)) {
        let mut names = Vec::new();
        for stmt in &fd.body {
            walk(stmt, &mut |node| match node {
                Node::Let {
                    name, value: of, ..
                } if of.span() == value => names.push(name.clone()),
                _ => {}
            });
        }
        for stmt in &fd.body {
            walk(stmt, &mut |node| {
                found |= matches!(node, Node::Lit(crate::ast::Literal::Ident(of), _)
                    if names.contains(of));
                if let Node::Assign { name, .. } = node {
                    found |= names.contains(name);
                }
            });
        }
    }
    found
}

/// Turn each noted report whose wrong use is not seen into a warning.
pub(super) fn judge(items: &[Node], src: &str, file: Option<&str>, errs: &mut [Diagnostic]) {
    let noted = TO_JUDGE.with(|all| std::mem::take(&mut *all.borrow_mut()));
    if noted.is_empty() {
        return;
    }
    let mut all = Vec::new();
    functions(items, &mut all);
    let known = writers(&all);
    for (report, value, message) in noted {
        let (seen, rest) = match report {
            Report::Wider => (
                written(value, &all, &known),
                "here it is taken as it is, and a write through the wider type would put a number \
                 into the narrow list that it cannot hold",
            ),
            Report::Mixed => (
                read_as_list(value, &all),
                "here the value is taken as it is, and the number must not be read as a list",
            ),
            Report::Raw => (
                used(value, &all),
                "nothing reads the name here, so it is taken as it is",
            ),
        };
        if seen {
            continue;
        }
        let at = Place::from_offsets(src, value.start(), value.end(), file);
        for old in errs.iter_mut() {
            let place = old.span.as_ref().map(|old| (old.line, old.column));
            if old.message == message && place == Some((at.line, at.column)) {
                old.severity = Severity::Warning;
                old.code = VALUE_CHANGE_CODE;
                old.message = format!("{message}; {rest}");
            }
        }
    }
}
