// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The records and lists of the source walk (`admit.rs`): which value stands at which place. The
//! compiler has no such check behind it, so a value that is not proven here is refused.

use super::admit::Source;
use super::records::TEXT;
use super::types::{Cell, Check, Ty, equal, reject};
use crate::ast::{BinOp, Literal, Node, StructLitField, TypeAnn};
use std::collections::BTreeMap;

const NO_FIELD: &str = "lane.source.struct";

/// Env key of the fact that a name holds 0 or 1. `?` cannot begin an identifier
/// (`alloc_size` and `arrays` have keys of the same kind).
pub(super) fn truth_key(name: &str) -> String {
    format!("?{name}")
}

impl Source<'_> {
    /// The type of `node` at a place of the type `wanted`. A literal in brackets is a list only at
    /// the place of one, and each of its elements stands at the place of a cell.
    pub(super) fn taken(
        &mut self,
        node: &Node,
        wanted: Option<Ty>,
        env: &mut BTreeMap<String, Ty>,
    ) -> Check<Ty> {
        match (node, wanted) {
            (Node::ArrayLit { elements, .. }, Some(Ty::List(cell))) => {
                for element in elements {
                    equal(self.node(element, env)?, cell.ty())
                        .map_err(|r| r.located(element.span().start()))?;
                }
                Ok(Ty::List(cell))
            }
            _ => self.node(node, env),
        }
    }

    /// What the cells of `node` hold, when it is a list.
    pub(super) fn cells(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> Option<Cell> {
        match self.node(node, env) {
            Ok(Ty::List(cell)) => Some(cell),
            _ => None,
        }
    }

    /// The cells that `for x in node` goes over. A literal in brackets has the kind of its first
    /// element.
    pub(super) fn looped(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> Option<Cell> {
        let Node::ArrayLit { elements, .. } = node else {
            return self.cells(node, env);
        };
        let cell = match elements.first().map(|first| self.node(first, env)) {
            Some(Ok(Ty::Record(id))) => Cell::Record(id),
            _ => Cell::Word,
        };
        let list = Ty::List(cell);
        (self.taken(node, Some(list), env) == Ok(list)).then_some(cell)
    }

    /// `value` stands at the place of the declared type `wanted` in a record.
    fn stored(&mut self, value: &Node, wanted: Ty, env: &mut BTreeMap<String, Ty>) -> Check<()> {
        let ty = self.taken(value, Some(wanted), env)?;
        equal(ty, wanted)?;
        // The place of a `bool` holds 0 or 1, and `equal` lets a number pass there.
        if wanted == Ty::Bool && !self.is_truth(value, env) {
            return reject("lane.type.mismatch");
        }
        Ok(())
    }

    /// After `let name = init;` without a written type: a name that the function never assigns
    /// again keeps the truth value of a comparison.
    pub(super) fn learn_truth(
        &mut self,
        name: &str,
        init: &Node,
        env: &mut BTreeMap<String, Ty>,
    ) -> Option<(String, Ty)> {
        let kept = !self.assigned.contains(name) && self.is_truth(init, env);
        kept.then(|| (truth_key(name), Ty::Bool))
    }

    /// Is the value of `node` 0 or 1? The comparison and the logic of the lane have the type of a
    /// word (`types::binary`), so their form says it.
    fn is_truth(&mut self, node: &Node, env: &mut BTreeMap<String, Ty>) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_truth(inner, env),
            Node::Lit(Literal::Int(n), _) => matches!(n, 0 | 1),
            Node::Lit(Literal::Ident(name), _) => {
                env.get(name) == Some(&Ty::Bool) || env.contains_key(&truth_key(name))
            }
            Node::Logical { .. } | Node::Not { .. } => true,
            Node::Binary { op, .. } => matches!(
                op,
                BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
            ),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => [then_branch, other].into_iter().all(|body| {
                let mut inner = env.clone();
                body.split_last().is_some_and(|(last, front)| {
                    self.block(front, &mut inner).is_ok() && self.is_truth(last, &mut inner)
                })
            }),
            _ => self.node(node, env) == Ok(Ty::Bool),
        }
    }

    /// The key of the cast of `value`, which has the type `from`, to `to`, when the compiler has
    /// refused the program and takes no such cast. It makes a pointer only from a value that it proves
    /// to be a word of 64 bits (`nb_ptrc_src_w64` in `examples/mindc_mind/main.mind`), and gives one
    /// back only as such a word. It says `unsupported construct` to each other cast, with no reason. The
    /// lane has no such proof and takes these programs; this names a cast that is surely none of a word.
    pub(super) fn refused_cast(
        &mut self,
        value: &Node,
        from: Ty,
        to: &TypeAnn,
        env: &mut BTreeMap<String, Ty>,
    ) -> Option<&'static str> {
        self.callees.records.behind_refusal.then_some(())?;
        let mut bare = value;
        while let Node::Paren(inner, _) = bare {
            bare = inner;
        }
        match (to, from) {
            // A number that is written out is a word to the compiler, `true` too.
            _ if matches!(bare, Node::Lit(Literal::Int(_), _)) => None,
            (TypeAnn::RawPtr { .. }, Ty::I32 | Ty::U32 | Ty::Small(_))
            | (TypeAnn::ScalarI32 | TypeAnn::ScalarU32, Ty::Ptr) => Some("lane.type.int_width"),
            (TypeAnn::RawPtr { .. }, _) if from == Ty::Bool || self.is_truth(bare, env) => {
                Some("lane.bool.width")
            }
            (TypeAnn::RawPtr { .. }, _) if matches!(bare, Node::FieldAccess { .. }) => {
                Some("lane.source.cast")
            }
            _ => None,
        }
    }

    /// `receiver.field`: a field of the record that the receiver has.
    pub(super) fn field(
        &mut self,
        receiver: &Node,
        field: &str,
        env: &mut BTreeMap<String, Ty>,
    ) -> Check<Ty> {
        let of = self.node(receiver, env)?;
        // The compiler reads no field of a record that has no name yet, and gives no reason.
        let mut made = receiver;
        while let Node::Paren(inner, _) = made {
            made = inner;
        }
        if self.callees.records.behind_refusal && matches!(made, Node::StructLit { .. }) {
            return reject(NO_FIELD).map_err(|r| r.located(made.span().start()));
        }
        let found = self.callees.records.field(of, field);
        found.unwrap_or_else(|| reject(NO_FIELD))
    }

    /// `Name { field: value, .. }`: the values run as written, and the record is its address.
    pub(super) fn made(
        &mut self,
        name: &str,
        fields: &[StructLitField],
        env: &mut BTreeMap<String, Ty>,
    ) -> Check<Ty> {
        let records = self.callees.records;
        if records.makes_words(name) {
            for field in fields {
                equal(self.node(&field.value, env)?, Ty::I64)?;
            }
            return Ok(Ty::I64);
        }
        let Some(Ty::Record(id)) = records.named(name) else {
            return reject(NO_FIELD);
        };
        let Some(declared) = records.fields(id) else {
            return reject(NO_FIELD);
        };
        for (at, field) in fields.iter().enumerate() {
            let twice = fields[..at].iter().any(|before| before.name == field.name);
            let Some((_, ty)) = declared.iter().find(|(of, _)| *of == field.name) else {
                return reject(NO_FIELD);
            };
            if twice {
                return reject(NO_FIELD);
            }
            let wanted = ty.clone()?;
            self.stored(&field.value, wanted, env)
                .map_err(|r| r.located(field.value.span().start()))?;
        }
        if fields.len() != declared.len() {
            return reject(NO_FIELD);
        }
        Ok(Ty::Record(id))
    }

    /// `receiver.field = value` in a record of the program.
    pub(super) fn field_store(
        &mut self,
        receiver: &Node,
        field: &str,
        value: &Node,
        env: &mut BTreeMap<String, Ty>,
    ) -> Check<Ty> {
        let of = self.node(receiver, env)?;
        let records = self.callees.records;
        let wanted = match of {
            Ty::Record(id) if records.fields(id).is_some() => records.field(of, field),
            _ => None,
        };
        let wanted = wanted.unwrap_or_else(|| reject(NO_FIELD))?;
        self.stored(value, wanted, env)?;
        Ok(Ty::Unit)
    }

    /// `a == b` of two texts: the lowering writes a call, and the compiler judges the rest
    /// (`lane.string.equality`).
    pub(super) fn is_text_equality(op: BinOp, left: Ty, right: Ty) -> bool {
        let text = Ty::Record(TEXT);
        matches!(op, BinOp::Eq | BinOp::Ne) && left == text && right == text
    }
}
