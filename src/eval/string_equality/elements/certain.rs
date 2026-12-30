// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does a read of a field, of a record that is written out in a place of another record type, give
//! another word than the declared one? The lines that read it are followed in `followed`, and the
//! print of a stored text is in `printed`. Everything else about such a value is a warning.

use crate::ast::{Literal, Node, TypeAnn};

use super::super::facts::{Decls, Env};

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
        if !is_all_zero(value) && self.reads_two_fields(a, b, path) {
            return true;
        }
        self.reads_wrongly(a, b, path)
            && !is_all_zero(value)
            && !self.reads_no_other_word(a, b, path, value)
            && !self.reads_one_layout((a, b), path, value, env)
    }

    /// Judge the statement `at` of the list `stmts` where it binds a list or a map: a written text
    /// that a line prints as a number.
    pub(in super::super) fn judge_reads(&self, stmts: &[Node], at: usize, env: &Env) {
        self.one_type(&stmts[at], env);
        self.note_number(stmts, at, env);
        let Node::Let {
            name,
            ann: Some(ty),
            value,
            ..
        } = &stmts[at]
        else {
            return;
        };
        self.judge_prints(&self.fact_in(ty, env), name, value, &stmts[at + 1..], env);
    }
}
