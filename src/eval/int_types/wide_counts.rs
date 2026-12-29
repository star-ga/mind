// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the typing pass says about the text of a source, for warnings: here the constant counts
//! that a shift of literals does not take as they are written, and in `unread_args` the
//! arguments that no code reads.
//!
//! A count is taken modulo the width of the place (docs/errors.md), so `(1 << 8) - 1` in a `u8`
//! shifts by 0. The program has that value; a warning says so. The pass that types the shift finds
//! the count, so both read one width.

use super::lowering::table;
use super::open_shifts::exact;
use std::collections::BTreeSet;

use super::ty::Int;
use super::unread_args::{Unread, may_be_unread};
use super::{Engine, Typer};
use crate::ast::{BitOp, Node, TypeAnn};
use crate::eval::{callees, type_aliases::LocalTypeAliases};
use crate::type_checker::nerve_walk;

/// The notes of one source, each in the order of the source.
#[derive(Default)]
pub(crate) struct Notes {
    pub(crate) wide: BTreeSet<WideCount>,
    pub(crate) unread: BTreeSet<Unread>,
}

/// A constant count, at or above the width of the place of its shift.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct WideCount {
    /// The offsets of the count in the source.
    pub(crate) at: (usize, usize),
    pub(crate) count: i64,
    pub(crate) bits: u32,
    /// The written type of the place.
    pub(crate) place: String,
}

/// The notes of `source`; none for a source that does not parse. A type from another module is
/// not known here: a shift that goes to one, and a method of such a value, are left out.
pub(crate) fn source_notes(source: &str, file: Option<&str>) -> Notes {
    let shifts = source.contains("<<") || source.contains(">>");
    let methods = [".len", ".length", ".get", ".contains", ".has"];
    if !shifts && !methods.iter().any(|m| source.contains(m)) {
        return Notes::default();
    }
    let Some(tree) = crate::parser::one_parse::parse(source) else {
        return Notes::default();
    };
    let items = &tree.0.items;
    if !shifts
        && !items
            .iter()
            .any(|i| nerve_walk::any(i, &|n| may_be_unread(n)))
    {
        return Notes::default();
    }
    let (mut module, _) = std::rc::Rc::unwrap_or_clone(tree);
    // A method has the types of its function; the check reports the faults that this finds.
    crate::eval::desugar_traits(&mut module, source, file);
    let aliases = LocalTypeAliases::new(&module.items);
    let _active = aliases.install();
    callees::install(&module, &aliases);
    let table = table(&module);
    let mut typer = Typer::new(&table, Engine::Lowering);
    typer.items(&module);
    typer.notes
}

impl Typer<'_> {
    /// Note the wide counts of `value`, an open value that has the type `int` of its `place`.
    pub(super) fn note_counts(
        &mut self,
        value: &Node,
        int: Int,
        place: &TypeAnn,
        hidden: &[String],
    ) {
        match value {
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. } => self.note_counts(inner, int, place, hidden),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                right,
                ..
            } => {
                self.note_counts(left, int, place, hidden);
                // A block around the value can hide a constant: there only a number counts.
                let count = match hidden {
                    [] => self.number(right),
                    _ => exact(right, Int::Wide),
                };
                let bits = int.bits();
                if let Some(count) = count.filter(|count| *count >= i64::from(bits)) {
                    let at = right.span();
                    self.notes.wide.insert(WideCount {
                        at: (at.start(), at.end()),
                        count,
                        bits,
                        place: crate::doc::render_type(place),
                    });
                }
            }
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.note_counts(left, int, place, hidden);
                self.note_counts(right, int, place, hidden);
            }
            _ => {}
        }
    }
}
