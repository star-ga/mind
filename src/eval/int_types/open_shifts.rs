// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A shift of integer literals has the type of its place.
//!
//! A literal takes the type of its place, a shift has the type of its left side, and a count is
//! taken modulo that width (docs/errors.md): `let m: u8 = 1 << c` is 2 for a `c` of 9. No engine
//! reads the place, so this pass writes the type beside each literal, `(1 as u8) << c`, and types
//! the value again. An `i64` place needs no word: each engine shifts a plain literal at 64 bits. A
//! `u64` place needs one only where an operator reads the sign of a shifted value.

use super::ty::{Int, Ty, arith, element, holds as small_holds, int_of, through_ref};
use super::{Engine, Typer};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::eval::struct_resolver::pattern_names;

impl Typer<'_> {
    /// `value` goes into a place of the type `place`: type each open shift in it.
    pub(super) fn settle(&mut self, value: &mut Node, place: &TypeAnn) -> Option<Ty> {
        // The updates of `rebind` stand in `value` already, and that pass writes no type.
        let open = self.engine != Engine::Updates && self.settle_in(value, place, &mut Vec::new());
        open.then(|| self.expr(value))
    }

    /// The place of an operand that is a literal is the type of the operand beside it.
    pub(super) fn settle_beside(
        &mut self,
        (left, l): (&mut Node, &mut Ty),
        (right, r): (&mut Node, &mut Ty),
    ) {
        let (value, of, place) = match (&*l, &*r) {
            (Ty::Lit, Ty::Is(place)) => (left, l, place.clone()),
            (Ty::Is(place), Ty::Lit) => (right, r, place.clone()),
            _ => return,
        };
        if let Some(ty) = self.settle(value, &place) {
            *of = ty;
        }
    }

    /// The branches of an `if` or a `match` and the elements of an array have one type.
    pub(super) fn settle_joined(&mut self, node: &mut Node, ty: &Ty) {
        let of = match node {
            Node::If { .. } | Node::Match { .. } => ty.int(),
            Node::ArrayLit { .. } => element(ty.clone()).int(),
            _ => None,
        };
        if let (Some(Int::Narrow(_) | Int::Half(_) | Int::U64), Ty::Is(place)) = (of, ty) {
            self.settle(node, place);
        }
    }

    /// `hidden` holds the names of the blocks and arms around `value`: they are out of scope here.
    fn settle_in(&mut self, value: &mut Node, place: &TypeAnn, hidden: &mut Vec<String>) -> bool {
        let mark = hidden.len();
        match &*value {
            Node::Block { stmts, .. } => hide(stmts, hidden),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                hide(then_branch, hidden);
                hide(else_branch.as_deref().unwrap_or_default(), hidden);
            }
            Node::Match { arms, .. } => {
                let names = arms.iter().flat_map(|arm| pattern_names(&arm.pattern));
                hidden.extend(names.map(str::to_string));
            }
            _ => {}
        }
        let place = self.decls.resolve(place);
        let ends = Self::ends(value);
        let mut found = false;
        if !ends.is_empty() {
            for end in ends {
                found |= self.settle_in(end, &place, hidden);
            }
        } else if let Some(int) = int_of(&place) {
            if self.open(value, int, hidden) {
                self.note_counts(value, int, &place, hidden);
                if int != Int::Wide {
                    self.ask(value, &place);
                    found = shifts(value, int) && (int != Int::U64 || reads_sign(value));
                }
                if found {
                    self.write(value, &place);
                }
            }
        } else {
            for (part, ty) in self.parts(value, &place) {
                found |= self.settle_in(part, &ty, hidden);
            }
        }
        hidden.truncate(mark);
        found
    }

    /// Is `node` made of literals that a value of the type `int` can be? A shift is, when the
    /// value that it moves is: the count has a type of its own.
    fn open(&self, node: &Node, int: Int, hidden: &[String]) -> bool {
        match node {
            // A literal above `i64::MAX` is a negative word, and a `u64`.
            Node::Lit(Literal::Int(n), _) => int == Int::U64 || holds(int, *n),
            Node::Lit(Literal::Ident(name), span) => match self.bound(name) {
                _ if hidden.contains(name) => false,
                Some(bound) if !self.decls.qualified(*span) => bound.ty == Ty::Lit,
                // A constant without a written type; the check refuses one with the type `i64`.
                _ => {
                    let ty = self.decls.constant(name, *span);
                    int != Int::U64 && ty.is_some_and(|ty| int_of(&ty) == Some(Int::Wide))
                }
            },
            Node::Neg { operand, .. } => match negative(operand) {
                Some(n) => holds(int, n),
                None => self.open(operand, int, hidden),
            },
            Node::Paren(inner, _) | Node::BitNot { operand: inner, .. } => {
                self.open(inner, int, hidden)
            }
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                ..
            } => self.open(left, int, hidden),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            }
            | Node::Bitwise { left, right, .. } => {
                self.open(left, int, hidden) && self.open(right, int, hidden)
            }
            _ => false,
        }
    }

    /// An operand that stands in a `let` of its own (`operand_order`) has its place here: the
    /// function is typed once more with it.
    fn ask(&mut self, node: &Node, place: &TypeAnn) {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                if self
                    .bound(name)
                    .and_then(|bound| bound.open)
                    .is_some_and(|at| self.asked.insert(at, place.clone()).is_none())
                {
                    self.again = true;
                }
            }
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. }
            | Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left: inner,
                ..
            } => self.ask(inner, place),
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.ask(left, place);
                self.ask(right, place);
            }
            _ => {}
        }
    }

    /// Write `place` beside each literal of an open value.
    fn write(&mut self, node: &mut Node, place: &TypeAnn) {
        match node {
            Node::Neg { operand, .. } if negative(operand).is_none() => self.write(operand, place),
            Node::Lit(..) | Node::Neg { .. } => self.cast(node, place),
            Node::Paren(inner, _) | Node::BitNot { operand: inner, .. } => self.write(inner, place),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                right,
                ..
            } => {
                self.write(left, place);
                // The back end shifts a plain literal by an `i32`, and a `u64` by 64 bits only.
                if int_of(place) == Some(Int::U64) && exact(right, Int::Wide).is_none() {
                    self.cast(right, &TypeAnn::ScalarI64);
                }
            }
            Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
                self.write(left, place);
                self.write(right, place);
            }
            _ => {}
        }
    }
}

/// Add the names that `stmts` bind.
fn hide(stmts: &[Node], hidden: &mut Vec<String>) {
    for stmt in stmts {
        match stmt {
            Node::Let { name, .. } => hidden.push(name.clone()),
            Node::LetTuple { names, .. } => hidden.extend(names.iter().cloned()),
            _ => {}
        }
    }
}

/// Is `node`, of the type `ty`, a value of literals that no place gave a type: an `i64`?
pub(super) fn is_plain(node: &Node, ty: &Ty) -> bool {
    *ty == Ty::Lit && !high(node)
}

impl Typer<'_> {
    /// The type of `a & b`, `a | b` or `a ^ b` of the types `l` and `r`; with `later`, the one of
    /// release 0.11.
    pub(super) fn joined_type(&self, (l, r): (Ty, Ty), later: bool) -> Ty {
        // The integer behind a borrow gives its type to the result in this release too.
        let borrowed = matches!(arith(l.clone(), r.clone()), Ty::Is(TypeAnn::Ref { .. }));
        let joined = joined_bits(through_ref(l), through_ref(r), arith);
        match borrowed || later {
            true => joined,
            false => self.bits_type(joined),
        }
    }

    /// The type of `a & b`, `a | b` or `a ^ b` by the type `joined` of both. Of 8 or 16 bits the
    /// result fits and asks for no width, like a literal (docs/errors.md); from release 0.11 on it
    /// has the type of the operands.
    pub(super) fn bits_type(&self, joined: Ty) -> Ty {
        match joined.int() {
            Some(Int::Narrow(_)) => self.mixed.types.by_release(Ty::Lit, joined),
            _ => joined,
        }
    }

    /// The type of a shift of `left`, where `own` is the type that the bits of `left` have.
    pub(super) fn shift_type(&mut self, left: &Node, own: &Ty) -> Ty {
        if !joins_bits(left) {
            return own.clone();
        }
        let ty = self.bits_type(own.clone());
        self.note_type(left, &ty);
        ty
    }
}

/// The type `join` of two operands of `&`, `|` or `^`. Of two small types of which none holds the
/// other one it is an `i64`.
pub(crate) fn joined_bits(left: Ty, right: Ty, join: fn(Ty, Ty) -> Ty) -> Ty {
    match (left.int(), right.int()) {
        (Some(Int::Narrow(a)), Some(Int::Narrow(b)))
            if !small_holds(a, b) && !small_holds(b, a) =>
        {
            Ty::Is(TypeAnn::ScalarI64)
        }
        _ => join(left, right),
    }
}

/// Is `node` the value of a `&`, a `|` or a `^`?
pub(super) fn joins_bits(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => joins_bits(inner),
        Node::Bitwise { op, .. } => matches!(op, BitOp::And | BitOp::Or | BitOp::Xor),
        _ => false,
    }
}

/// Does `node` hold a literal above `i64::MAX`?
fn high(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(n), _) => *n < 0,
        Node::Neg { operand, .. } => negative(operand).is_none() && high(operand),
        Node::Paren(inner, _) | Node::BitNot { operand: inner, .. } => high(inner),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            high(left) || high(right)
        }
        _ => false,
    }
}

/// The number `-n` of the literal `n`.
fn negative(operand: &Node) -> Option<i64> {
    match operand {
        Node::Paren(inner, _) => negative(inner),
        Node::Lit(Literal::Int(n), _) => Some(n.wrapping_neg()),
        _ => None,
    }
}

fn holds(int: Int, n: i64) -> bool {
    match int {
        Int::Wide => true,
        Int::U64 => n >= 0,
        Int::Narrow(kind) | Int::Half(kind) => apply_narrow_kind(n, kind) == n,
    }
}

/// Does the value of `node` come from a shift that its type changes? The count of a shift does
/// not say so.
fn shifts(node: &Node, int: Int) -> bool {
    match node {
        Node::Bitwise {
            op: BitOp::Shl | BitOp::Shr,
            ..
        } => exact(node, int).is_none(),
        Node::Paren(inner, _)
        | Node::Neg { operand: inner, .. }
        | Node::BitNot { operand: inner, .. } => shifts(inner, int),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            shifts(left, int) || shifts(right, int)
        }
        _ => false,
    }
}

/// Does an operator of the open value `node` read the sign of a number that is not a literal?
fn reads_sign(node: &Node) -> bool {
    let own = match node {
        Node::Bitwise {
            op: BitOp::Shr,
            left,
            ..
        } => exact(left, Int::U64).is_none(),
        Node::Binary {
            op: BinOp::Div | BinOp::Mod,
            left,
            right,
            ..
        } => exact(left, Int::U64).is_none() || exact(right, Int::U64).is_none(),
        _ => false,
    };
    own || match node {
        Node::Paren(inner, _)
        | Node::Neg { operand: inner, .. }
        | Node::BitNot { operand: inner, .. }
        | Node::Bitwise {
            op: BitOp::Shl | BitOp::Shr,
            left: inner,
            ..
        } => reads_sign(inner),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            reads_sign(left) || reads_sign(right)
        }
        _ => false,
    }
}

/// The number of a shift of literals when it is the same one at 64 bits and at the type `int`.
pub(super) fn exact(node: &Node, int: Int) -> Option<i64> {
    match node {
        Node::Lit(Literal::Int(n), _) => (*n >= 0 && holds(int, *n)).then_some(*n),
        Node::Paren(inner, _) => exact(inner, int),
        Node::Bitwise {
            op, left, right, ..
        } => {
            let (left, count) = (exact(left, int)?, exact(right, Int::Wide)?);
            let count = u32::try_from(count).ok().filter(|n| *n < int.bits())?;
            let moved = match op {
                BitOp::Shl => i64::try_from(i128::from(left) << count).ok()?,
                BitOp::Shr => left >> count,
                _ => return None,
            };
            holds(int, moved).then_some(moved)
        }
        _ => None,
    }
}
