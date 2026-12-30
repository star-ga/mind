// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names in scope: what a `let` binds, and what an assignment gives to a name.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::operators::has_length;
use super::types::{self, Ty, const_value};
use super::{Stores, Want, addresses, canonical, foreign};
use crate::ast::{BinOp, BitOp, Literal, Node};
use crate::opt::fold::const_int;

pub(super) struct Bound {
    pub(super) name: String,
    pub(super) ty: Ty,
    /// The type stands in the source, so an assignment has to fit it.
    pub(super) written: bool,
    /// The value, when the source fixes it: an immutable `let` that nothing assigns.
    pub(super) constant: Option<foreign::Constant>,
    /// What a number holds.
    pub(super) held: addresses::Held,
    /// The value, when it is a list, a `Some`, an `Ok` or an `Err` of written numbers (`parts`).
    pub(super) literal: Option<Node>,
    /// The value has 64 bits, although its parts have fewer: see [`Stores::widthless`].
    pub(super) widthless: bool,
    /// The type with 64 bits of a value that is made of a counter: see `whole`.
    pub(super) whole: Option<Ty>,
    /// A map or a set gives the value: see [`Stores::of_map`].
    pub(super) of_map: bool,
    /// A list in the source gives the value, so the name holds its elements: see [`Stores::is_table`].
    pub(super) table: bool,
}

impl Stores<'_> {
    pub(super) fn bind(&mut self, name: &str, ty: Ty, written: bool) {
        self.names.push(Bound {
            name: name.to_string(),
            ty,
            written,
            constant: None,
            held: addresses::Held::Number,
            literal: None,
            widthless: false,
            whole: None,
            of_map: false,
            table: false,
        });
    }

    pub(super) fn bound(&self, name: &str) -> Option<&Bound> {
        self.names.iter().rev().find(|bound| bound.name == name)
    }

    /// The type of an `if` or a `match` on `head` that gives a `left` or a `right`.
    pub(super) fn either(&mut self, head: &Node, left: Ty, right: Ty) -> Ty {
        if left.differs(&right) {
            self.widened = Some(head.span());
        }
        left.merge(right)
    }

    /// Whether `value` is an `if` or a `match` whose arms have two integer types.
    fn widens(&self, value: &Node) -> bool {
        match value {
            Node::Paren(inner, _) => self.widens(inner),
            Node::If { cond: head, .. }
            | Node::Match {
                scrutinee: head, ..
            } => self.widened == Some(head.span()),
            _ => false,
        }
    }

    /// Whether `node` has 64 bits, although the type that is known of it has fewer: a constant
    /// without a written type is an `i64`. A narrow value beside a literal gives its own width.
    pub(super) fn widthless(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. } => self.widthless(inner),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                ..
            } => self.widthless(left),
            Node::Bitwise { left, right, .. }
            | Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => {
                let sides = [&**left, &**right].map(|side| {
                    let literal = const_int(side).is_some();
                    (literal || self.widthless(side), self.whole_constant(side))
                });
                sides.iter().any(|side| side.1) || sides.iter().all(|side| side.0)
            }
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_some_and(|bound| bound.widthless) || self.whole_constant(node)
            }
            _ => false,
        }
    }

    /// Whether `node` names a module constant without a written type.
    fn whole_constant(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.whole_constant(inner),
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_none() && const_value(name).is_some()
            }
            _ => false,
        }
    }

    /// A `let`, a `let` of a tuple or an assignment.
    pub(super) fn named(&mut self, node: &Node) {
        match node {
            Node::Let {
                name,
                ann,
                value,
                mutable,
                ..
            } => {
                let ann = ann.as_ref().map(canonical);
                let want = ann.as_ref().map(|ty| Want {
                    ty,
                    place: "a variable",
                });
                let found = self.node(value, want);
                let whole = match &ann {
                    Some(_) => None,
                    None => self.whole(value, &found),
                };
                if let Some(ty) = &ann {
                    self.fit_list((name, *mutable), ty, value);
                }
                let held = self.held(value);
                if ann.is_none() {
                    self.mixed_arms(value);
                    self.wide_untyped(value, &found, "a variable without a written type", true);
                    self.mixed_list(value);
                }
                let high = types::above_i64(value);
                let found = if high { Ty::u64() } else { found.fixed() };
                // Read before the name is bound: `let x = x + 1` reads the outer `x`.
                let constant = self.fixed(name, ann.as_ref(), value, *mutable);
                let written = ann.is_some();
                let widthless = !written && self.widthless(value);
                let of_map = !written && self.of_map(value);
                let table = ann.as_ref().is_none_or(has_length) && self.is_table(value);
                // Two types of its arms say the type as a written one does.
                let found = if self.widens(value) {
                    found
                } else {
                    found.free()
                };
                self.bind(name, ann.map_or(found, Ty::Is), written);
                let literal = self.literal_of(name, value, *mutable);
                self.fix(constant, held, literal);
                let bound = self.names.last_mut().expect("the name just bound");
                (bound.widthless, bound.of_map, bound.table) = (widthless, of_map, table);
                self.mark_whole(name, whole.map(|ty| ty.fixed().free()));
            }
            Node::LetTuple { names, value, .. } => {
                let of = self.node(value, None);
                let whole = self.whole(value, &of);
                for (at, name) in names.iter().enumerate() {
                    self.bind(name, of.part(at).free(), false);
                    let whole = whole.as_ref().map(|whole| whole.part(at).free());
                    self.mark_whole(name, whole);
                }
            }
            Node::Assign { name, value, .. } => {
                let bound = self.bound(name);
                let target = bound.map(|bound| (bound.written, bound.ty.clone()));
                let widthless = bound.is_some_and(|bound| bound.widthless || bound.whole.is_some());
                let written = target.as_ref().filter(|(written, _)| *written);
                let found = self.store(value, written.map(|(_, ty)| ty.clone()), "a variable");
                self.taken(name, value, &found);
                // A name of a constant without a written type is an `i64`.
                match target.map(|(written, ty)| (written, ty.unmarked())) {
                    Some((false, Ty::Is(ty))) if !widthless => {
                        self.untyped_name(value, &found, &ty)
                    }
                    Some((false, Ty::Is(_) | Ty::Int)) => {
                        self.wide_untyped(value, &found, "a variable", false)
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
}
