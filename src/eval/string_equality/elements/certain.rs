// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusals that need a read: a local name gets a value of another kind, and a line that runs
//! next, in the same list of statements, uses a word that it reads wrongly. Everything else about
//! such a value is a warning. The value is a written record of another layout, in a variable or in a
//! field of one, with a read of a field of another type (see `declared`), also under a second name;
//! the print of a stored text is in `printed`.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::ast::{Literal, Node, TypeAnn};
use crate::type_checker::nerve_walk;

use super::super::facts::{Decls, Env, Fact, fn_key, site};
use super::declared::Read;
use super::written;

/// What one part of a line does before it reads the field that is looked for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// It uses a value that is read wrongly.
    Found,
    /// The next part runs, and the record is as it was.
    Next,
    /// What follows may not run, or may find another record in the name.
    Stop,
}

/// A name or a call, and the fields that are read of it one after the other: `a.p.x` is `a` with
/// `p`, `x`, and `a` alone has none.
type Chain<'a> = (&'a Node, Vec<&'a str>);

fn chain(node: &Node) -> Option<Chain<'_>> {
    match node {
        Node::Lit(Literal::Ident(_), _) | Node::Call { .. } => Some((node, Vec::new())),
        Node::Paren(inner, _) => chain(inner),
        Node::FieldAccess {
            receiver, field, ..
        } => {
            let (root, mut fields) = chain(receiver)?;
            fields.push(field.as_str());
            Some((root, fields))
        }
        _ => None,
    }
}

/// The search for a line that uses a field which it misreads: a literal of one record type stands
/// in a place of another one, and the lines behind it run one after the other.
pub(super) struct Search<'a> {
    decls: &'a Decls,
    /// The declared record type of the place, and the one of the literal.
    records: (&'a str, &'a str),
    literal: &'a Node,
    env: &'a Env,
    /// The place: a name and the fields that lead to the record, `h` and `a` for `h.a`.
    name: &'a str,
    to: Vec<&'a str>,
    /// The function whose call gives the record, too.
    function: Option<&'a str>,
    /// The other names that a line gives the record or what it reads of it.
    names: RefCell<BTreeMap<&'a str, Chain<'a>>>,
}

impl<'a> Search<'a> {
    pub(super) fn new(
        decls: &'a Decls,
        records: (&'a str, &'a str),
        (literal, env): (&'a Node, &'a Env),
        (name, to): (&'a str, Vec<&'a str>),
        function: Option<&'a str>,
    ) -> Self {
        Search {
            decls,
            records,
            literal,
            env,
            name,
            to,
            function,
            names: RefCell::default(),
        }
    }

    /// Does one of `lines`, which run one after the other, surely use a misread value?
    pub(super) fn finds(&self, lines: &'a [Node]) -> bool {
        self.names.borrow_mut().clear();
        self.first(lines) == Step::Found
    }

    /// The first of `parts` that is not [`Step::Next`].
    fn first(&self, parts: impl IntoIterator<Item = &'a Node>) -> Step {
        let mut steps = parts.into_iter().map(|part| self.scan(part));
        steps.find(|step| *step != Step::Next).unwrap_or(Step::Next)
    }

    /// The fields that `node` reads of the place, beginning with those that lead to the record;
    /// `None` for a value of anything else.
    fn read(&self, node: &'a Node) -> Option<Chain<'a>> {
        let (mut root, mut fields) = chain(node)?;
        if let Node::Lit(Literal::Ident(name), _) = root {
            if let Some((of, first)) = self.names.borrow().get(name.as_str()) {
                root = of;
                fields.splice(0..0, first.iter().copied());
            }
        }
        let held = match root {
            Node::Call { callee, .. } => self.function == Some(fn_key(callee)),
            root => is_name(root, self.name),
        };
        held.then_some((root, fields))
    }

    /// What is read of the record itself: `None` where `fields` do not lead behind it.
    fn behind<'f>(&self, fields: &'f [&'a str]) -> Option<&'f [&'a str]> {
        let behind = fields.strip_prefix(self.to.as_slice())?;
        (!behind.is_empty()).then_some(behind)
    }

    /// Do the fields `fields` of the place give another word than the declared one?
    fn is_wrong(&self, fields: &[&'a str]) -> bool {
        let (records, value) = (self.records, self.literal);
        let behind = self.behind(fields);
        behind.is_some_and(|path| self.decls.misreads(records, path, value, self.env))
    }

    /// Has a name with the written type `ann` the declared type of what `fields` read? A name of
    /// another record type reads the record by that type.
    fn keeps_type(&self, fields: &[&'a str], ann: Option<&TypeAnn>) -> bool {
        let Some(path) = fields.strip_prefix(self.to.as_slice()) else {
            return false;
        };
        let Some(ann) = ann else {
            return true;
        };
        let start = Some(Fact::Record(self.records.0.to_string()));
        let declared = path.iter().fold(start, |of, field| match of? {
            Fact::Record(owner) => self.decls.written_field_fact(&owner, field),
            _ => None,
        });
        declared.is_some_and(|declared| declared == self.decls.fact_in(ann, self.env))
    }

    /// A line gives the name `bound` the value `value`.
    fn bind(&self, bound: &'a str, ann: Option<&TypeAnn>, value: &'a Node) -> Step {
        let read = self.read(value);
        let named = read.filter(|(_, fields)| {
            // A value that only gets another name is not used yet: the line runs on.
            self.is_wrong(fields) || self.keeps_type(fields, ann)
        });
        let step = match named.is_some() {
            true => Step::Next,
            false => self.scan(value),
        };
        let mut names = self.names.borrow_mut();
        names.remove(bound);
        if bound == self.name {
            return last(step);
        }
        names.extend(named.map(|read| (bound, read)));
        step
    }

    fn scan(&self, node: &'a Node) -> Step {
        if let Some((_, fields)) = self.read(node) {
            return match self.behind(&fields) {
                Some(_) if self.is_wrong(&fields) => Step::Found,
                Some(_) => Step::Next,
                None if fields.is_empty() || self.to.starts_with(&fields) => {
                    // The record goes elsewhere: another name or a call may write into it.
                    Step::Stop
                }
                None => Step::Next,
            };
        }
        let go = |node: &'a Node| self.scan(node);
        match node {
            Node::Lit(..) => Step::Next,
            Node::Paren(inner, _) => go(inner),
            Node::Neg { operand, .. }
            | Node::Not { operand, .. }
            | Node::BitNot { operand, .. } => go(operand),
            Node::As { expr, .. } => go(expr),
            Node::FieldAccess { receiver, .. } => go(receiver),
            Node::Binary { left, right, .. } => self.first([&**left, &**right]),
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, right, .. } => self.first([&**left, &**right]),
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => self.first(elements),
            Node::StructLit { fields, .. } => self.first(fields.iter().map(|f| &f.value)),
            Node::Let {
                name, ann, value, ..
            } => self.bind(name, ann.as_ref(), value),
            Node::Assign { name, value, .. } => self.bind(name, None, value),
            Node::LetTuple { names, value, .. } => {
                let step = go(value);
                let bound = |name: &str| names.iter().any(|n| n == name);
                self.names.borrow_mut().retain(|name, _| !bound(name));
                match bound(self.name) {
                    true => last(step),
                    false => step,
                }
            }
            Node::Logical { left, .. } => last(go(left)),
            Node::If { cond, .. } | Node::Assert { cond, .. } => last(go(cond)),
            Node::Match { scrutinee, .. } => last(go(scrutinee)),
            Node::Return {
                value: Some(value), ..
            }
            | Node::FieldAssign { value, .. } => last(go(value)),
            Node::Call { args, .. } | Node::Print { args, .. } => last(self.first(args)),
            Node::MethodCall { receiver, args, .. } => {
                let parts = std::iter::once(&**receiver).chain(args);
                last(self.first(parts))
            }
            Node::IndexAccess {
                receiver, index, ..
            } => last(self.first([&**receiver, &**index])),
            _ => Step::Stop,
        }
    }
}

/// These parts run, and what comes after them may not.
fn last(step: Step) -> Step {
    match step {
        Step::Next => Step::Stop,
        step => step,
    }
}

/// Is `node` the name `name`?
fn is_name(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(n), _) if n == name)
}

/// The written type of the `let` in `before`, a list of statements, that binds the name at the
/// site `of`. Only a statement of this list holds its name inside the list, so one step finds it.
fn declared_here(before: &[Node], of: usize) -> Option<&TypeAnn> {
    let offset = of.checked_sub(before.as_ptr() as usize)?;
    match before.get(offset / size_of::<Node>())? {
        Node::Let {
            name,
            ann: Some(ty),
            ..
        } if site(name) == of => Some(ty),
        _ => None,
    }
}

/// Is `node` a record that is written out here?
fn is_literal(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_literal(inner),
        Node::StructLit { .. } => true,
        _ => false,
    }
}

/// Is `node` written as `0`, `0.0` or `false`?
fn is_zero(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_zero(inner),
        Node::Lit(Literal::Int(n), _) => *n == 0,
        Node::Lit(Literal::Float(n), _) => n.to_bits() == 0,
        Node::Lit(Literal::Ident(n), _) => n == "false",
        _ => false,
    }
}

/// Is each part of the record `node` written as zero? All fields read as zero there.
fn is_all_zero(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_all_zero(inner),
        Node::StructLit { fields, .. } => fields.iter().all(|part| is_all_zero(&part.value)),
        Node::ArrayLit { elements, .. } => elements.iter().all(is_all_zero),
        _ => is_zero(node),
    }
}

/// The record literal that `value` surely is: itself, or what the `let` of a name writes where
/// that `let` stands in `lines` and nothing else there uses the name, which could store into the
/// record. The type of a name does not say which record it holds.
pub(super) fn literal_of<'a>(value: &'a Node, lines: &'a [Node], env: &Env) -> Option<&'a Node> {
    let name = match value {
        Node::Paren(inner, _) => return literal_of(inner, lines, env),
        Node::Lit(Literal::Ident(name), _) => name,
        _ => return is_literal(value).then_some(value),
    };
    let (of, _) = env.get(name)?.site?;
    let (mut written, mut used) = (None, false);
    for line in lines {
        nerve_walk::walk(line, &mut |node| match node {
            Node::Let {
                name: bound, value, ..
            } if site(bound) == of => written = Some(&**value),
            Node::Assign { name: to, .. } => used |= to == name,
            Node::Lit(Literal::Ident(at), span) => used |= at == name && *span != value.span(),
            _ => {}
        });
    }
    written.filter(|value| !used && is_literal(value))
}

impl Decls {
    /// Is `node` a value that is written out here and is not zero?
    fn is_written_not_zero(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_written_not_zero(inner),
            Node::Neg { operand, .. } => self.is_written_not_zero(operand),
            Node::Lit(Literal::Ident(n), _) => {
                n == "true" || n.contains("::") || self.is_variant(n)
            }
            Node::Lit(..) => !is_zero(node),
            Node::Call { callee, .. } => {
                self.is_variant(callee) || self.builtin_variant(callee).is_some()
            }
            Node::StructLit { .. } | Node::Tuple { .. } | Node::ArrayLit { .. } => true,
            _ => false,
        }
    }

    /// Is the word that the chain `path` reads in `value`, a literal of the type `b` that is read
    /// as one of the type `a`, zero or not seen here? Zero has all bits 0, so it reads as zero
    /// there too.
    fn reads_no_other_word(&self, a: &str, b: &str, path: &[&str], value: &Node) -> bool {
        let fields = match value {
            Node::Paren(inner, _) => return self.reads_no_other_word(a, b, path, inner),
            Node::StructLit { fields, .. } => fields,
            _ => return true,
        };
        let (Some(x), Some(y), Some((field, rest))) =
            (self.layout(a), self.layout(b), path.split_first())
        else {
            return false;
        };
        let at = x.iter().position(|(name, _)| name == field);
        let both = at.and_then(|at| Some((&x[at], &y[self.read_for(&x, &y, at)?])));
        let Some(((_, t), (name, u))) = both else {
            return false;
        };
        let Some(part) = fields.iter().find(|part| &part.name == name) else {
            return false;
        };
        match (rest, t, u) {
            ([], ..) => !self.is_written_not_zero(&part.value),
            (_, TypeAnn::Named(t), TypeAnn::Named(u)) => {
                self.reads_no_other_word(t, u, rest, &part.value)
            }
            _ => false,
        }
    }

    /// Does the read of `path` in `value`, a literal of the record `b` in a place of the record
    /// `a`, give another word than the declared one?
    pub(super) fn misreads(
        &self,
        (a, b): (&str, &str),
        path: &[&str],
        value: &Node,
        env: &Env,
    ) -> bool {
        self.reads_wrongly(a, b, path)
            && !is_all_zero(value)
            && !self.reads_no_other_word(a, b, path, value)
            && !self.reads_one_layout((a, b), path, value, env)
    }

    /// Judge the statement `at` of the list `stmts` where it gives a local or a field a record:
    /// refuse a record of another layout at a place of a declared type when a line that runs next
    /// uses a field that it reads wrongly.
    pub(in super::super) fn judge_reads(&self, stmts: &[Node], at: usize, env: &Env) {
        self.one_type(&stmts[at], env);
        let lines = (&stmts[..at], &stmts[at + 1..]);
        match &stmts[at] {
            Node::Let {
                name, ann, value, ..
            } => {
                let declared = ann.as_ref().map(|ty| self.fact_in(ty, env));
                match &declared {
                    Some(Fact::Record(_)) | None => {}
                    Some(declared) => self.judge_prints(declared, name, value, lines.1, env),
                }
                self.judge_place(declared.as_ref(), (name, Vec::new()), value, lines, env);
            }
            Node::Assign { name, value, .. } => {
                let bound = env.get(name).and_then(|bound| bound.site);
                let ty = bound.and_then(|(of, _)| declared_here(&stmts[..at], of));
                let declared = ty.map(|ty| self.fact_in(ty, env));
                self.judge_place(declared.as_ref(), (name, Vec::new()), value, lines, env);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                let Some((Node::Lit(Literal::Ident(name), _), mut to)) = chain(receiver) else {
                    return;
                };
                let Fact::Record(owner) = self.value_fact(receiver, env) else {
                    return;
                };
                to.push(field);
                let declared = self.written_field_fact(&owner, field);
                self.judge_place(declared.as_ref(), (name, to), value, lines, env);
            }
            _ => {}
        }
    }

    /// The place gets `value`: judge it, and each record that is written out in a field of it.
    fn judge_place<'a>(
        &'a self,
        declared: Option<&'a Fact>,
        (name, to): (&'a str, Vec<&'a str>),
        value: &'a Node,
        lines: (&'a [Node], &'a [Node]),
        env: &'a Env,
    ) {
        if let Some(declared @ Fact::Record(_)) = declared {
            self.judge_read(declared, (name, to.clone()), value, lines, env);
        }
        let Node::StructLit {
            name: of, fields, ..
        } = written(value)
        else {
            return;
        };
        let Some(owner) = self.literal_struct(of) else {
            return;
        };
        // A place of another record type reads the fields by that type: `judge_read` has done it.
        if declared.is_some_and(|declared| *declared != Fact::Record(owner.clone())) {
            return;
        }
        for field in fields {
            if !matches!(written(&field.value), Node::StructLit { .. }) {
                continue;
            }
            let declared = self.written_field_fact(&owner, &field.name);
            let to = [&to[..], &[field.name.as_str()]].concat();
            self.judge_place(declared.as_ref(), (name, to), &field.value, lines, env);
        }
    }

    /// The place gets `value` between the lines `before` and `next`.
    fn judge_read(
        &self,
        declared: &Fact,
        place: (&str, Vec<&str>),
        value: &Node,
        (before, next): (&[Node], &[Node]),
        env: &Env,
    ) {
        let Some(literal) = literal_of(value, before, env) else {
            return;
        };
        let found = self.value_for(declared, literal, env);
        let (Fact::Record(a), Fact::Record(b)) = (declared, &found) else {
            return;
        };
        if self.reads_as(a, b) == Read::Right {
            return;
        }
        if Search::new(self, (a, b), (literal, env), place, None).finds(next) {
            let text = self.other_text(declared, &found);
            self.misplace(Some((text, false)), value.span());
        }
    }
}
