// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which values are made of a counter that is a `u64`: a range that starts at a `u64` gives it, and no
//! program wrote it: `let m = i;`, `[i, 5]`, `Some(i)`, and what is read out of them. The same holds for the
//! payload of a sum that starts with `None`: a later value gives its type.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::held::ends;
use super::ways::payload_of;
use crate::ast::{BinOp, BitOp, Literal, MatchArm, Node, TypeAnn};
use crate::eval::int_types::ty::{Int, Ty};
use crate::eval::int_types::{Bound, Typer};
use crate::eval::struct_resolver::pattern_names;
use crate::type_checker::nerve_walk::any;

pub(super) fn is_arithmetic(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
    )
}

/// Is `ty` a `u64`, or a sum or a tuple with one? The word of a mask with it keeps the rules of a `u64`.
fn has_u64(ty: &Ty) -> bool {
    match ty {
        Ty::Is(TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts }) => {
            parts.iter().any(|part| has_u64(&Ty::of(part)))
        }
        _ => ty.int() == Some(Int::U64),
    }
}

/// The origin `of` of a name of the type `ty`: a default of 64 bits keeps the rules of a first value.
pub(in crate::eval::int_types) fn kept(of: Option<Origin>, ty: &Ty) -> Option<Origin> {
    fn small(ty: &Ty) -> bool {
        match ty {
            Ty::Is(TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts }) => {
                parts.iter().any(|part| small(&Ty::of(part)))
            }
            _ => ty.int().is_some_and(|int| int.bits() < 64),
        }
    }
    of.filter(|of| *of != Origin::Default || small(ty))
}

/// Where a type comes from that no program wrote.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The bounds of a range.
    Counter,
    /// A later value of a sum.
    Payload,
    /// The default of `unwrap_or`, where nothing says the payload of the sum.
    Default,
    /// The first value of a variable.
    First,
}

/// What an operand has to do with a value whose type no program wrote.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::eval::int_types) enum Made {
    Without,
    Of(Origin),
    /// Of a variable that starts with such a value and gets other values too.
    OfVariable(Origin),
}

impl Origin {
    /// Has a value of 8, 16 or 32 bits with this origin no width before 0.11?
    pub(crate) fn waits(self) -> bool {
        matches!(self, Origin::Payload | Origin::Default)
    }
}

impl Made {
    pub(super) fn origin(self) -> Option<Origin> {
        match self {
            Made::Without => None,
            Made::Of(origin) | Made::OfVariable(origin) => Some(origin),
        }
    }
}

impl Typer<'_> {
    /// Is the value of `node` made of a counter or of a later payload, and no cast gives it another type?
    /// Asked before the node is typed, for the pass writes casts of its own.
    pub(in crate::eval::int_types) fn counted(&self, node: &Node) -> Option<Origin> {
        let mut origins = [Origin::Counter, Origin::Payload, Origin::Default].into_iter();
        origins.find(|origin| self.made_of(node, &|bound| bound.unwritten == Some(*origin)))
    }

    /// [`Self::counted`] of an operand, where the check asks (`unheld`).
    pub(in crate::eval::int_types) fn made(&self, node: &Node) -> Made {
        if !self.mixed.unheld.asked() {
            return Made::Without;
        }
        let Some(origin) = self.counted(node) else {
            return Made::Without;
        };
        match self.made_of(node, &|bound| bound.unwritten.is_some() && bound.changes) {
            true => Made::OfVariable(origin),
            false => Made::Of(origin),
        }
    }

    /// Does `body`, behind `pattern` on a value that is made of such a payload, give a value of a name of the
    /// pattern? The names are not in scope yet. A `u64` keeps its rules, as in a mask.
    fn made_in_arm(&self, of: &Node, arm: &MatchArm, asks: &dyn Fn(&Bound) -> bool) -> bool {
        let small = |bound: &Bound| asks(bound) && !has_u64(&bound.ty);
        let names = pattern_names(&arm.pattern);
        let named = |node: &Node| match node {
            Node::Lit(Literal::Ident(name), _) => names.iter().any(|of| **of == **name),
            _ => false,
        };
        ends(&arm.body).into_iter().any(|end| any(end, &named)) && self.made_of(of, &small)
    }

    fn made_of(&self, node: &Node, asks: &dyn Fn(&Bound) -> bool) -> bool {
        let of = |node: &Node| self.made_of(node, asks);
        let last = |stmts: &[Node]| stmts.last().is_some_and(of);
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(asks),
            Node::Paren(inner, _) | Node::Try { inner, .. } | Node::Ref { inner, .. } => of(inner),
            Node::Neg { operand, .. } | Node::BitNot { operand, .. } => of(operand),
            Node::Binary {
                op, left, right, ..
            } => is_arithmetic(*op) && (of(left) || of(right)),
            Node::Bitwise {
                op, left, right, ..
            } => {
                let shift = matches!(op, BitOp::Shl | BitOp::Shr);
                let small = |bound: &Bound| asks(bound) && !has_u64(&bound.ty);
                of(left) || !shift && self.made_of(right, &small)
            }
            Node::ArrayLit { elements, .. } | Node::Tuple { elements, .. } => {
                elements.iter().any(of)
            }
            Node::IndexAccess { receiver, .. } => of(receiver),
            // A part of a tuple; the field of a struct has a written type.
            Node::FieldAccess {
                receiver, field, ..
            } => field.parse::<usize>().is_ok() && of(receiver),
            Node::MethodCall {
                receiver, method, ..
            } => {
                let hands_on = matches!(
                    method.as_str(),
                    "unwrap"
                        | "unwrap_or"
                        | "unwrap_err"
                        | "expect"
                        | "get"
                        | "last"
                        | "pop"
                        | "clone"
                );
                // No name stands for the default, so it is asked as one that has this origin.
                let default = || {
                    let unwritten = Some(Origin::Default);
                    let bound = Bound::new(Ty::No, false);
                    asks(&Bound { unwritten, ..bound }) && self.says_no_payload(receiver)
                };
                hands_on && of(receiver) || method == "unwrap_or" && default()
            }
            Node::Call { callee, args, span } => {
                let sum = payload_of(callee).is_some();
                let generic = || {
                    let found = self.decls.callee(callee, *span);
                    found.is_some_and(|found| !found.type_params.is_empty())
                };
                args.iter().any(of) && (sum || generic())
            }
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch) || last(other),
            Node::Match {
                scrutinee, arms, ..
            } => (arms.iter()).any(|arm| of(&arm.body) || self.made_in_arm(scrutinee, arm, asks)),
            _ => false,
        }
    }

    /// The names that a pattern, a loop or a `let` bound since `mark` have parts of such a value.
    pub(in crate::eval::int_types) fn count_names(&mut self, counted: Option<Origin>, mark: usize) {
        if counted.is_some() {
            for at in mark..self.order.len() {
                let name = self.order[at].clone();
                self.mark(&name, |bound| bound.unwritten = kept(counted, &bound.ty));
            }
        }
    }
}
