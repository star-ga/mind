// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The forms where a lost integer type changes a value: an operator, a `let`, a call.

use super::mixed::first_sign::Ask;
use super::open_shifts::{is_plain, joins_bits};
use super::shown::Lat;
use super::ty::{Int, Ty, arith, int_of, is_float, number_beside, through_ref};
use super::variants::{self, Binding};
use super::{Engine, Numbers, Typer, above_i64, keyed};
use crate::ast::{BinOp, BitOp, Literal, MatchArm, Node, Pattern, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::eval::operand_order::is_operand;
use crate::eval::struct_patterns::{HIDDEN, WRONG_STRUCT};
use crate::opt::fold::const_int;

/// The last name in the `match` of [`Typer::read_number`]: no program can write it.
const NUMBER: &str = "$number";

/// Is `node` the number of an enum value already? A value that is typed again has it one time.
fn gives_number(node: &Node) -> bool {
    matches!(node, Node::Match { arms, .. }
        if matches!(arms.last(), Some(MatchArm { pattern: Pattern::Ident(name), .. }) if name == NUMBER))
}

impl Typer<'_> {
    pub(super) fn let_stmt(&mut self, node: &mut Node) -> Ty {
        let Node::Let {
            name,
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
        let mut ty = self.at(value, want.as_ref());
        if keyed {
            // The parts are typed already: a copy gives their types once more.
            ty = self.keyed(&mut value.clone());
        }
        if let Some(place) = self.asked.get(span).cloned() {
            ty = self.settle(value, &place).unwrap_or(ty);
        }
        let mut open = None;
        let written = declared.is_some();
        // No element type is written here: the value may give it, or a later one.
        let open_element = match &declared {
            Some(TypeAnn::Named(name)) => name == "Vec",
            Some(_) => false,
            None => true,
        };
        if let Some(declared) = declared {
            self.payload_declared(value, &declared, &mut ty);
            self.store(value, &ty, &declared);
            self.fill(value, &declared);
            self.rounded(value, &ty, &declared);
            if name.starts_with(HIDDEN) && !self.same_struct(&ty, &declared) {
                self.note_other_struct(value.span(), &ty);
                self.decls.refuse(value.span(), WRONG_STRUCT);
            }
            ty = Ty::Is(self.vec_kept(declared, &ty));
        } else {
            self.note_mark(*span, value);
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
        let single = self.single(value);
        if !written && self.fixed_value(value) {
            open = Some(*span);
        }
        let half = ann.is_none() && matches!(ty.int(), Some(Int::Half(_))) && self.is_half(value);
        let (ty, vec) = match open_element {
            true => self.vec_start(*span, value, ty),
            false => (ty, None),
        };
        self.bind(name, ty, true);
        let constant = self.held_constant(value);
        self.mark(name, |bound| {
            (bound.half, bound.single, bound.constant) = (half, single, constant);
        });
        if let Some(bound) = self.names.get_mut(name.as_str()).and_then(|s| s.last_mut()) {
            bound.open = open;
            bound.from = (!written).then_some(from);
            bound.vec = vec;
        }
        Ty::No
    }

    pub(super) fn cast_expr(&mut self, node: &mut Node) -> Ty {
        let Node::As { expr, ty, .. } = node else {
            return Ty::No;
        };
        let from = through_ref(self.whole(expr));
        let to = self.decls.resolve(ty);
        if is_float(&to) {
            self.ask_sign(expr, None);
        }
        // The evaluator reads no alias.
        if self.engine == Engine::Evaluator && *ty != to {
            *ty = to.clone();
            self.changed = true;
        }
        if from.int() == Some(Int::U64) && is_float(&to) {
            self.show_unsigned(expr);
        }
        let all = self.numbers(&from);
        let written = self.engine != Engine::Updates && !gives_number(expr);
        if written && !all.is_empty() && int_of(&to).is_some() {
            self.read_number(expr, all);
        }
        Ty::Is(to)
    }

    /// The cast of an enum value reads the number of its variant and not the tag: `e as i64` runs
    /// as `(match e { E::A => 7, E::B => 8, }) as i64`.
    pub(super) fn read_number(&mut self, expr: &mut Node, mut all: Numbers) {
        let span = expr.span();
        if self.engine == Engine::Evaluator {
            // Its value has no tag. Two enums of one name with other numbers: the cast stops.
            all.retain(|path, (_, number)| crate::eval::enum_cmp::one_number(path, *number));
        }
        let arm = |(path, (tag, number))| {
            let args = Vec::new();
            let pattern = match self.engine {
                Engine::Lowering | Engine::Updates => Pattern::Literal(Literal::Int(tag)),
                Engine::Evaluator => Pattern::EnumVariant { path, args },
            };
            (pattern, Literal::Int(number))
        };
        // No value has another tag: this arm makes the `match` complete.
        let rest = NUMBER.to_string();
        let rest = (Pattern::Ident(rest.clone()), Literal::Ident(rest));
        let arms = all.into_iter().map(arm).chain([rest]);
        let arms = arms.map(|(pattern, body)| MatchArm {
            pattern,
            guard: None,
            body: Node::Lit(body, span),
            span,
        });
        let value = std::mem::replace(expr, Node::Lit(Literal::Int(0), span));
        *expr = Node::Match {
            scrutinee: Box::new(value),
            arms: arms.collect(),
            span,
        };
        self.changed = true;
    }

    pub(super) fn assign(&mut self, name: &str, value: &mut Node) -> Ty {
        let place = self.bound(name).cloned();
        let want = place.as_ref();
        let mut ty = self.at(value, want.and_then(|bound| variants::written(&bound.ty)));
        let Some(target) = place else {
            return Ty::No;
        };
        self.give(target.from, &target.ty, &ty);
        self.keep_marks(name, &target, value);
        self.payload_written(name, &target.ty, &mut ty, value);
        if let Ty::Is(place) = &target.ty {
            self.fill(value, place);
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
            // The evaluator keeps no width with a name.
            (Some(Int::Narrow(_) | Int::Half(_)), _, Ty::Is(ann))
                if self.engine == Engine::Evaluator && target.ty != ty =>
            {
                self.cast(value, ann);
            }
            (_, _, Ty::Is(ann)) => {
                self.store(value, &ty, ann);
                self.f32_taken(name, value, &ty, ann);
            }
            _ => {}
        }
        Ty::No
    }

    pub(super) fn unary(&mut self, node: &mut Node) -> Ty {
        let (Node::Neg { operand, .. } | Node::BitNot { operand, .. }) = &mut *node else {
            return Ty::No;
        };
        let ty = self.expr(operand);
        self.payload_negated(operand, &ty);
        // `~a` of a `u8` has 8 bits, and `-a` of an `i8` wraps at 8 bits.
        let wraps = match ty.int() {
            Some(Int::Narrow(_)) => true,
            Some(Int::Half(_)) => !self.is_half(operand),
            _ => false,
        };
        if let (true, Ty::Is(ann)) = (wraps, &ty) {
            self.cast(node, ann);
        }
        if let Ty::Is(ann) = &ty {
            self.float_neg(node, ann);
        }
        ty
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
        let (mut l, mut r) = if matches!(op, BinOp::Eq | BinOp::Ne) {
            self.place_beside(left, right);
            let (l, r) = (self.whole(left), self.whole(right));
            self.join_sums(&l, &r, *span);
            (l, r)
        } else {
            (self.expr(left), self.expr(right))
        };
        self.payload_beside([&mut *left, &mut *right], [&mut l, &mut r], *span);
        self.settle_beside((&mut **left, &mut l), (&mut **right, &mut r));
        let number = |node: &Node, own: &Ty, beside: &Ty| match (own, const_int(node)) {
            (Ty::Lit, Some(n)) => number_beside(n, beside),
            _ => own.clone(),
        };
        (l, r) = (number(left, &l, &r), number(right, &r, &l));
        (l, r) = (through_ref(l), through_ref(r));
        self.wide_beside((&mut **left, &l), (&mut **right, &r));
        self.f32_beside((&mut **left, &mut l), (&mut **right, &mut r));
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
        if matches!(&read, Lat::Narrow(width) if int != Int::Narrow(*width)) {
            // The engine reads one narrow operand only: write the type of the other one.
            for (side, own) in [(&mut *left, &l), (&mut *right, &r)] {
                if self.lattice(side) == Lat::Neutral && own.int().is_some() {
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
        if !matches!(op, BitOp::Shl | BitOp::Shr) {
            let (mut l, mut r) = (self.expr(left), self.expr(right));
            self.settle_beside((&mut **left, &mut l), (&mut **right, &mut r));
            self.wide_beside((&mut **left, &l), (&mut **right, &r));
            // Of 8 or 16 bits the result fits and asks for no width, like a literal (docs/errors.md).
            return match arith(l, r) {
                ty if matches!(ty.int(), Some(Int::Narrow(_))) => Ty::Lit,
                ty => ty,
            };
        }
        if *op == BitOp::Shr {
            self.ask_sign(left, Some(Ask::Bits));
        }
        // The left operand alone gives the type of a shift, and its width the count.
        let (own, r) = (through_ref(self.shifted(left)), self.expr(right));
        let l = match own.int() {
            Some(Int::Narrow(_)) if joins_bits(left) => Ty::Lit,
            _ => own.clone(),
        };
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
        match (l.int(), &l) {
            (Some(Int::Narrow(width)), Ty::Is(ann)) if self.lattice(left) != Lat::Narrow(width) => {
                self.cast(left, ann);
            }
            // The value of `a | b` needs no cut to 8 or 16 bits, but the count is one of that width.
            (None, _) if l == Ty::Lit && op == BitOp::Shr => {
                if let (Some(int), Ty::Is(ann)) = (own.int(), &own) {
                    let width = 0..i64::from(int.bits());
                    if !self.number(right).is_some_and(|n| width.contains(&n)) {
                        self.cast(left, ann);
                    }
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
                arith(l, r)
            }
            _ => self.expr(node),
        }
    }
}
