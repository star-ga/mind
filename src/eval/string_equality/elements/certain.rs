// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusals that need a read: a local name gets a value of another kind, and a line that runs
//! next, in the same list of statements, reads it wrongly. Everything else about such a value is
//! a warning. The value is a written record of another layout with a read of a field of another
//! type (see `declared`); the print of a stored text is in `printed`.

use crate::ast::{Literal, Node, TypeAnn};
use crate::type_checker::nerve_walk;

use super::super::borders::named;
use super::super::facts::{Decls, Env, Fact, site};
use super::declared::Read;

/// What one part of a line does before it reads the field that is looked for.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Step {
    /// It reads that field.
    Found,
    /// The next part runs, and the record is as it was.
    Next,
    /// What follows may not run, or may find another record in the name.
    Stop,
}

/// Says of a name or a call, and of the chain of fields that is read of it, whether that read
/// gives a wrong value.
type Wrong<'a> = dyn Fn(&Node, &[&str]) -> bool + 'a;

/// The first of `parts` that is not [`Step::Next`], for the record that `name` holds.
pub(super) fn first<'a>(
    parts: impl IntoIterator<Item = &'a Node>,
    name: &str,
    wrong: &Wrong<'_>,
) -> Step {
    let mut steps = parts.into_iter().map(|part| scan(part, name, wrong));
    steps.find(|step| *step != Step::Next).unwrap_or(Step::Next)
}

/// Is `node` the name `name`?
pub(super) fn is_name(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(n), _) if n == name)
}

/// The name or the call that `node` reads fields of, and these fields one after the other: `a.p.x`
/// is `a` with `p`, `x`, and `a` alone has none.
fn path(node: &Node) -> Option<(&Node, Vec<&str>)> {
    match node {
        Node::Lit(Literal::Ident(_), _) | Node::Call { .. } => Some((node, Vec::new())),
        Node::Paren(inner, _) => path(inner),
        Node::FieldAccess {
            receiver, field, ..
        } => {
            let (root, mut fields) = path(receiver)?;
            fields.push(field.as_str());
            Some((root, fields))
        }
        _ => None,
    }
}

fn scan(node: &Node, name: &str, wrong: &Wrong<'_>) -> Step {
    if let Some((root, fields)) = path(node) {
        if !fields.is_empty() && wrong(root, &fields) {
            return Step::Found;
        }
        if is_name(root, name) {
            return match fields.is_empty() {
                // The record goes elsewhere: another name or a call may write into it.
                true => Step::Stop,
                false => Step::Next,
            };
        }
    }
    let go = |node: &Node| scan(node, name, wrong);
    // These parts run, and what comes after them may not.
    let last = |step: Step| match step {
        Step::Next => Step::Stop,
        step => step,
    };
    match node {
        Node::Lit(..) => Step::Next,
        Node::Paren(inner, _) => go(inner),
        Node::Neg { operand, .. } | Node::Not { operand, .. } | Node::BitNot { operand, .. } => {
            go(operand)
        }
        Node::As { expr, .. } => go(expr),
        Node::FieldAccess { receiver, .. } => go(receiver),
        Node::Binary { left, right, .. } => first([&**left, &**right], name, wrong),
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, right, .. } => first([&**left, &**right], name, wrong),
        Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
            first(elements, name, wrong)
        }
        Node::StructLit { fields, .. } => first(fields.iter().map(|f| &f.value), name, wrong),
        Node::Let {
            name: bound, value, ..
        }
        | Node::Assign {
            name: bound, value, ..
        } => {
            // A field that only gets a second name is not surely used: the line runs on.
            let only_named = path(value).is_some_and(|(root, fields)| {
                !fields.is_empty() && (is_name(root, name) || wrong(root, &fields))
            });
            let step = match only_named {
                true => Step::Next,
                false => go(value),
            };
            match bound == name {
                true => last(step),
                false => step,
            }
        }
        Node::LetTuple { names, value, .. } => match names.iter().any(|n| n == name) {
            true => last(go(value)),
            false => go(value),
        },
        Node::Logical { left, .. } => last(go(left)),
        Node::If { cond, .. } | Node::Assert { cond, .. } => last(go(cond)),
        Node::Match { scrutinee, .. } => last(go(scrutinee)),
        Node::Return {
            value: Some(value), ..
        }
        | Node::FieldAssign { value, .. } => last(go(value)),
        Node::Call { args, .. } | Node::Print { args, .. } => last(first(args, name, wrong)),
        Node::MethodCall { receiver, args, .. } => {
            let parts = std::iter::once(&**receiver).chain(args);
            last(first(parts, name, wrong))
        }
        Node::IndexAccess {
            receiver, index, ..
        } => last(first([&**receiver, &**index], name, wrong)),
        _ => Step::Stop,
    }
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

    /// Judge the statement `at` of the list `stmts` where it binds or assigns a local of a
    /// declared record type: refuse a record of another layout that the name gets there when a
    /// line that runs next reads a field of it wrongly.
    pub(in super::super) fn judge_reads(&self, stmts: &[Node], at: usize, env: &Env) {
        self.one_type(&stmts[at], env);
        let lines = (&stmts[..at], &stmts[at + 1..]);
        match &stmts[at] {
            Node::Let {
                name,
                ann: Some(ty),
                value,
                ..
            } => {
                let declared = self.fact_in(ty, env);
                match declared {
                    Fact::Record(_) => self.judge_read(&declared, name, value, lines, env),
                    _ => self.judge_prints(&declared, name, value, lines.1, env),
                }
            }
            Node::Assign { name, value, .. } => {
                let bound = env.get(name).and_then(|bound| bound.site);
                let Some(ty) = bound.and_then(|(of, _)| declared_here(&stmts[..at], of)) else {
                    return;
                };
                let declared = self.fact_in(ty, env);
                if matches!(declared, Fact::Record(_)) {
                    self.judge_read(&declared, name, value, lines, env);
                }
            }
            _ => {}
        }
    }

    /// `name` gets `value` between the lines `before` and `next`.
    fn judge_read(
        &self,
        declared: &Fact,
        name: &str,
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
        let wrong = |root: &Node, fields: &[&str]| {
            is_name(root, name) && self.misreads((a, b), fields, literal, env)
        };
        if first(next, name, &wrong) == Step::Found {
            let names = named(declared).zip(named(&found));
            let text = names.map(|(a, b)| (format!("{a} here, and this is {b}"), false));
            self.misplace(text, value.span());
        }
    }
}
