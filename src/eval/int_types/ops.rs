// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The forms where a lost integer type changes a value: an operator, a `let`, a call.

use super::mixed::{counted::kept, first_sign::Ask, held::is_outside};
use super::open_shifts::{is_plain, joined_bits, joins_bits};
use super::shown::Lat;
use super::two_arrays::joined;
use super::ty::{Int, Ty, arith, number_beside, through_ref};
use super::variants::{self, Binding};
use super::{Engine, Typer, above_i64, keyed};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::eval::operand_order::is_operand;
use crate::eval::struct_patterns::{HIDDEN, WRONG_STRUCT};
use crate::opt::fold::const_int;

impl Typer<'_> {
    pub(super) fn let_stmt(&mut self, node: &mut Node) -> Ty {
        let Node::Let {
            name,
            mutable,
            ann,
            value,
            span,
            ..
        } = node
        else {
            return Ty::No;
        };
        let from: Binding = (*span, 0);
        let declared = ann.as_ref().map(|ann| self.decls.resolve(ann));
        let want = declared.clone().or_else(|| self.variants.of(from).cloned());
        let keyed = declared.is_none() && keyed::is_literal(value);
        let counted = self.counted(value).filter(|_| declared.is_none());
        let made_later = self.mixed.unheld.made_later(*span);
        let mut unwritten = counted.or(made_later.filter(|_| declared.is_none()));
        self.whole_typed(value, declared.as_ref());
        let mut ty = self.at(value, want.as_ref());
        if keyed {
            // The parts are typed already: a copy gives their types once more.
            ty = self.keyed(&mut value.clone());
        }
        if self.fixed_base(name, value, &ty) {
            return Ty::No;
        }
        let declared = declared.or_else(|| self.copied(value));
        if let Some(place) = self.asked.get(span).cloned() {
            ty = self.settle(value, &place).unwrap_or(ty);
        }
        let (mut open, mut fixed, written) = (None, None, declared.is_some());
        // No element type is written here: the value may give it, or a later one.
        let open_element = match &declared {
            Some(TypeAnn::Named(name)) => name == "Vec",
            Some(_) => false,
            None => true,
        };
        if let Some(declared) = declared {
            self.payload_declared(value, &declared, &mut ty);
            self.store(value, &ty, &declared);
            let own = self.fill_name(value, &ty, &declared);
            self.rounded(value, &ty, &declared);
            if name.starts_with(HIDDEN) && !self.same_struct(&ty, &declared) {
                self.note_other_struct(value.span(), &ty);
                self.decls.refuse(value.span(), WRONG_STRUCT);
            }
            fixed = own.is_some().then(|| declared.clone());
            ty = Ty::Is(own.unwrap_or_else(|| self.vec_kept(declared, &ty)));
            if fixed.is_some() {
                *ann = Some(ty.clone().ann());
            }
        } else {
            self.note_mark(*span, value);
            if self.whole_constant(value) {
                ty = Ty::Is(TypeAnn::Named("u64".to_string()));
            }
            if ty == Ty::Lit {
                open = Some(*span);
                if above_i64(value) || self.unsigned.contains(span) {
                    ty = Ty::Is(TypeAnn::Named("u64".to_string()));
                }
            }
            let write = match ty.int() {
                Some(Int::Narrow(_)) => true,
                Some(Int::U64) => self.engine == Engine::Evaluator || !self.reads_unsigned(value),
                Some(Int::Half(_)) => self.engine == Engine::Evaluator,
                _ => {
                    keyed && self.engine == Engine::Lowering && ty != Ty::No
                        || self.writes_elements(value, &ty)
                }
            };
            if write && self.engine != Engine::Updates {
                *ann = Some(ty.clone().ann());
                self.changed = true;
            }
        }
        let (single, held) = (self.single(value), self.held_name(name, value));
        if !written && self.fixed_value(value) {
            open = Some(*span);
        }
        let may_be_half = matches!(ty.int(), Some(Int::Half(_))) && self.may_be_half(value);
        let half = ann.is_none() && may_be_half && self.is_half(value);
        let later = self.open_sum(written, counted.is_some(), &ty);
        self.unheld_start(value, &ty, unwritten);
        if later.is_some() {
            self.note_low_payloads(*span, value);
            if let Some(whole) = self.later_sum(*span, &ty) {
                self.unheld_payload(value, &ty, &whole);
                unwritten = unwritten.or(self.typed_later(*span, &ty));
                ty = whole;
            }
        }
        let (ty, vec) = match open_element {
            true => self.vec_start(*span, value, ty),
            false => (ty, None),
        };
        let table = open.and_then(|_| self.table(value));
        let literal = (!written).then(|| self.literal_length(value)).flatten();
        let seen = ann.is_some() || !self.unread_list(value);
        self.bind(name, ty, seen);
        let constant = self.held_constant(value);
        let looped = self.is_loop(value);
        self.mark(name, |bound| {
            (bound.half, bound.single, bound.constant) = (half, single, constant);
            (bound.may_be_half, bound.held) = (may_be_half, held);
            bound.open = open;
            bound.from = (!written).then_some(from);
            (bound.vec, bound.table, bound.looped) = (vec, table, looped);
            (bound.later, bound.changes) = (later, *mutable);
            bound.unwritten = kept(unwritten, &bound.ty);
            (bound.literal, bound.fixed) = (literal, fixed);
        });
        Ty::No
    }

    pub(super) fn assign(&mut self, name: &str, value: &mut Node) -> Ty {
        let (place, made) = (self.bound(name).cloned(), self.made(value));
        let want = place.as_ref();
        if place.as_ref().is_some_and(|bound| bound.is_fixed()) {
            self.lend(value);
        }
        let keeps = Self::may_keep_array(want, value);
        let written = want.filter(|_| !keeps);
        let written = written.and_then(|bound| variants::written(&bound.ty));
        if want.is_some_and(|bound| bound.ty.int().is_some()) {
            self.whole_place(value);
        }
        let mut ty = self.at(value, written);
        let Some(target) = place else {
            return Ty::No;
        };
        self.held_written(name, &target, (value, &ty));
        let given = self.new_length(name, &target, value, keeps);
        if self.is_loop(value) {
            self.mark(name, |bound| bound.looped = true);
        }
        self.give_later(&target, value, &ty, made);
        self.keep_marks(name, &target, value);
        self.payload_written(name, &target.ty, &mut ty, value);
        if let Ty::Is(place) = &target.ty {
            match &target.fixed {
                Some(written) => self.fill_again(value, &ty, (written, place)),
                None if given => {}
                None => self.fill_place(value, &ty, place),
            }
            if let Some(at) = target.vec {
                self.vec_taken(at, name, place, value, &ty);
            }
        }
        match (target.ty.int(), ty.int(), &target.ty) {
            (_, Some(Int::U64), _) if target.open.is_some() => {
                if !self.kept_signed(target.open, value) {
                    self.found.extend(target.open);
                }
            }
            // The evaluator keeps no width with a name, and a name of 32 bits takes a number of more bits whole.
            (Some(int @ (Int::Narrow(_) | Int::Half(_))), _, Ty::Is(ann))
                if target.ty != ty
                    && (self.engine == Engine::Evaluator || is_outside(value, int)) =>
            {
                self.cast(value, ann);
            }
            (_, _, Ty::Is(ann)) => {
                self.store(value, &ty, ann);
                self.f32_taken(name, value, &ty, ann);
            }
            _ => {}
        }
        if target.open.is_none() {
            self.new_list(&target.ty, value);
        }
        Ty::No
    }

    pub(super) fn binary(&mut self, node: &mut Node) -> Ty {
        let Node::Binary {
            op,
            left,
            right,
            span,
        } = &mut *node
        else {
            return Ty::No;
        };
        let op = *op;
        let made = [self.made(left), self.made(right)];
        let (mut l, mut r) = if matches!(op, BinOp::Eq | BinOp::Ne) {
            self.place_beside(left, right);
            let (l, r) = (self.whole(left), self.whole(right));
            self.join_sums(&l, &r, *span);
            (l, r)
        } else {
            (self.operand(left), self.operand(right))
        };
        self.note_sides(&l, &r);
        self.payload_beside([&mut *left, &mut *right], [&mut l, &mut r], *span);
        self.settle_beside((&mut **left, &mut l), (&mut **right, &mut r));
        let number = |node: &Node, own: &Ty, beside: &Ty| match (own, const_int(node)) {
            (Ty::Lit, Some(n)) => number_beside(n, beside),
            _ => own.clone(),
        };
        (l, r) = (number(left, &l, &r), number(right, &r, &l));
        (l, r) = (through_ref(l), through_ref(r));
        self.unheld_operand(op, [(&**left, &l), (&**right, &r)], made);
        self.wide_beside((&mut **left, &l), (&mut **right, &r));
        self.f32_beside((&mut **left, &mut l), (&mut **right, &mut r));
        self.whole_beside(op, (&mut **left, &mut l), (&mut **right, &mut r));
        self.ask_sides(op, (left, &l), (right, &r));
        // A name of no known type is wide, as both engines have it.
        let name = |node: &Node| matches!(node, Node::Lit(Literal::Ident(n), _) if !is_operand(n));
        let wide = |ty: &Ty, node: &Node| *ty == Ty::No && name(node);
        let mut ty = arith(l.clone(), r.clone());
        if ty.int() != Some(Int::U64) && (wide(&l, left) || wide(&r, right)) {
            ty = Ty::No;
        }
        let signed = !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Eq | BinOp::Ne
        );
        if signed
            && ty.int() == Some(Int::U64)
            && !self.reads_unsigned(left)
            && !self.reads_unsigned(right)
        {
            let is_left = l.int() == Some(Int::U64);
            self.show_unsigned(if is_left { &mut *left } else { &mut *right });
        }
        if !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
        ) {
            self.note_below_zero(node, &l, &r);
            self.mixed_comparison(node, &l, &r);
            return Ty::Is(TypeAnn::ScalarBool);
        }
        if matches!(op, BinOp::Div | BinOp::Mod) {
            self.unsigned_divisor(left, &l, &ty);
            self.unsigned_divisor(right, &r, &ty);
        }
        let Some(int) = ty.int() else {
            self.f32_result(node, &l, &r);
            return ty;
        };
        let read = Lat::join(self.lattice(left), self.lattice(right));
        let narrow = |ty: &Ty| matches!(ty.int(), Some(Int::Narrow(_)));
        let one = matches!(&read, Lat::Narrow(width) if int != Int::Narrow(*width));
        if one || !narrow(&ty) && (narrow(&l) || narrow(&r)) {
            // The engine reads one narrow operand only, or a narrow one that `lattice` does not
            // see (a name of a pattern, a field of an element): write the type of the other one.
            for (side, own) in [(&mut *left, &l), (&mut *right, &r)] {
                let writes = own.int().is_some() && (one || !narrow(own));
                if writes && self.lattice(side) == Lat::Neutral {
                    if let Ty::Is(own) = own {
                        self.cast(side, own);
                    }
                }
            }
        }
        let read = Lat::join(self.lattice(left), self.lattice(right));
        let lost = match int {
            Int::Narrow(width) => (read != Lat::Narrow(width)).then_some(width),
            Int::Half(width) => (!self.is_half(left) || !self.is_half(right)).then_some(width),
            Int::U64 | Int::Wide => None,
        };
        self.note_cut(node, int);
        if let (Some(width), Ty::Is(ann)) = (lost, &ty) {
            let number = self.number(node);
            if number.is_none_or(|n| apply_narrow_kind(n, width) != n) {
                self.cast(node, ann);
            }
        }
        ty
    }

    /// The exact number of an expression of literals and constants: one that its type holds
    /// needs no wrap.
    pub(super) fn number(&self, node: &Node) -> Option<i64> {
        match node {
            Node::Lit(Literal::Int(number), _) => Some(*number),
            Node::Lit(Literal::Ident(name), _) if self.bound(name).is_none() => {
                self.decls.number(name)
            }
            Node::Paren(inner, _) => self.number(inner),
            Node::Binary {
                op, left, right, ..
            } => {
                let (left, right) = (self.number(left)?, self.number(right)?);
                match op {
                    BinOp::Add => left.checked_add(right),
                    BinOp::Sub => left.checked_sub(right),
                    BinOp::Mul => left.checked_mul(right),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn bitwise(&mut self, node: &mut Node) -> Ty {
        let Node::Bitwise {
            op, left, right, ..
        } = &mut *node
        else {
            return Ty::No;
        };
        let made = [self.made(left), self.made(right)];
        if !matches!(op, BitOp::Shl | BitOp::Shr) {
            let (mut l, mut r) = (self.operand(left), self.operand(right));
            self.unheld_bits(*op, [(&**left, &l), (&**right, &r)], made);
            self.note_sides(&l, &r);
            self.settle_beside((&mut **left, &mut l), (&mut **right, &mut r));
            self.wide_beside((&mut **left, &l), (&mut **right, &r));
            return self.joined_type((l, r), self.reads_later(made));
        }
        if *op == BitOp::Shr {
            self.ask_sign(left, Some(Ask::Bits));
        }
        // The left operand alone gives the type of a shift, and its width the count.
        let (own, r) = (through_ref(self.shifted(left)), self.operand(right));
        self.unheld_bits(*op, [(&**left, &own), (&**right, &r)], made);
        self.note_sides(&own, &r);
        let l = self.shift_type(left, &own);
        let (op, wraps) = (
            *op,
            matches!(l.int(), Some(Int::Half(_))) && !self.is_half(left),
        );
        let written = self.engine != Engine::Updates;
        if written && wraps && !matches!(self.number(right), Some(0..32)) {
            let span = right.span();
            let count = std::mem::replace(&mut **right, Node::Lit(Literal::Int(31), span));
            **right = Node::Bitwise {
                op: BitOp::And,
                left: Box::new(Node::Paren(Box::new(count), span)),
                right: Box::new(Node::Lit(Literal::Int(31), span)),
                span,
            };
            self.changed = true;
        }
        match (own.int(), &own) {
            // `(a | b) << 2` is not cut, but the count of `>>` is one of the width of `a`.
            (Some(Int::Narrow(_)), _) if l == Ty::Lit && op == BitOp::Shl => {}
            (Some(int @ Int::Narrow(width)), Ty::Is(ann)) => {
                // `(a | b) >> 2` needs no cut: the value fits, and so does the written count.
                let held = |n: i64| (0..i64::from(int.bits())).contains(&n);
                let fits =
                    op == BitOp::Shr && joins_bits(left) && self.number(right).is_some_and(held);
                if !fits && self.lattice(left) != Lat::Narrow(width) {
                    self.cast(left, ann);
                }
            }
            (Some(Int::U64), _) if op == BitOp::Shr && !self.reads_unsigned(left) => {
                self.show_unsigned(left);
            }
            _ => {}
        }
        // The count gives no sign to the value: beside a signed or narrow one a `u64` is written
        // as the `i64` of its bits. The engine finds a `u64` in more forms than this pass reads.
        let count = r.int() == Some(Int::U64) && self.number(right).is_none();
        let signed = is_plain(left, &own)
            || matches!(own.int(), Some(Int::Wide | Int::Half(_) | Int::Narrow(_)));
        if signed && (count || self.reads_unsigned(right)) {
            self.cast(right, &TypeAnn::ScalarI64);
        }
        if let (true, BitOp::Shl, Ty::Is(ann)) = (wraps, op, &l) {
            self.cast(node, ann);
        }
        l
    }

    /// The type of the value that a shift moves. `a | b` of two `i8` asks for no width in
    /// arithmetic, but its value has the sign of an `i8`.
    fn shifted(&mut self, node: &mut Node) -> Ty {
        match node {
            Node::Paren(inner, _) => self.shifted(inner),
            Node::Bitwise {
                op: BitOp::And | BitOp::Or | BitOp::Xor,
                left,
                right,
                ..
            } => {
                let (mut l, mut r) = (self.shifted(left), self.shifted(right));
                self.settle_beside((&mut **left, &mut l), (&mut **right, &mut r));
                joined_bits(through_ref(l), through_ref(r), joined)
            }
            _ => self.operand(node),
        }
    }
}
