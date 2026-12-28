// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A decimal integer literal over the limit of `i64` where no `u64` takes it.
//!
//! The parser keeps the 64 bits of a literal up to `u64::MAX`, so above `i64::MAX` the word is
//! negative. E2408 refuses it in a place with another written integer type, and where the program
//! computes with it as an `i64` although no type is written there: an operand, a pattern, a
//! suffix, a value without a written type. It stays where a `u64` takes it: a written type, a
//! `u64` beside it, a name, a tuple part or an array element without a written type that gets it
//! directly, a loop. A cast says that the bits are wanted, and so does a hexadecimal, octal or
//! binary literal in a place with a written type or in a mask; `-9223372036854775808` and
//! `0 - 9223372036854775808` are one value. Beside a float, in a pattern or as an operand, the
//! number itself is meant and its 64 bits are another one, so E2408 refuses it there.

use super::super::canonical;
use super::Stores;
use super::types::{Ty, above_i64, const_value, integer, is_float};
use crate::ast::{BinOp, BitOp, Literal, MatchArm, Node, Span, TypeAnn};
use crate::eval::int_types::owners_types;
use crate::type_checker::qualified_enums::variant_payload_of;
use crate::type_checker::split_enum_variant_path;

mod literal_range;
use literal_range::Joined;
pub(crate) use literal_range::place_fault;

/// The code of an integer that its place cannot hold by its text.
pub(crate) const LITERAL_RANGE_CODE: &str = "E2408";

/// Whether `ty` is an integer type that holds no number over `i64::MAX`.
fn signed_or_narrow(ty: &TypeAnn) -> bool {
    integer(ty).is_some_and(|int| int.signed || int.bits < 64)
}

/// The number that the text at the start of `text` writes, when it is over `i64::MAX`.
fn wide_number(text: &str) -> Option<u64> {
    let (radix, digits) = match radix(text) {
        Some(radix) => (radix, &text[2..]),
        None => (10, text),
    };
    let digits = digits.chars().filter(|c| *c != '_');
    let digits: String = digits.take_while(|c| c.is_digit(radix)).collect();
    let number = u64::from_str_radix(&digits, radix).ok();
    number.filter(|n| *n > i64::MAX as u64)
}

/// The base of a number that is written in another one than ten.
pub(super) fn radix(text: &str) -> Option<u32> {
    match text.get(..2)? {
        "0x" | "0X" => Some(16),
        "0o" | "0O" => Some(8),
        "0b" | "0B" => Some(2),
        _ => None,
    }
}

/// Whether a value of the type `ty` is a float.
fn float(ty: &Ty) -> bool {
    matches!(ty, Ty::Float) || matches!(ty, Ty::Is(ty) | Ty::Free(ty) if is_float(ty))
}

fn bit_symbol(op: &BitOp) -> &'static str {
    match op {
        BitOp::And => "&",
        BitOp::Or => "|",
        BitOp::Xor => "^",
        BitOp::Shl => "<<",
        BitOp::Shr => ">>",
    }
}

impl Stores<'_> {
    pub(super) fn text_at(&self, span: Span) -> &str {
        self.src.get(span.start()..span.end()).unwrap_or_default()
    }

    /// The literal over the limit that decides the value of `node`: its place and its number.
    pub(super) fn over(&self, node: &Node, depth: usize) -> Option<(Span, u64)> {
        let last = |stmts: &[Node]| stmts.last().and_then(|tail| self.over(tail, depth));
        match node {
            Node::Lit(Literal::Int(n), span) if *n < 0 => {
                wide_number(self.text_at(*span)).map(|number| (*span, number))
            }
            // A constant without a written type is what its text says.
            Node::Lit(Literal::Ident(name), span) if depth < 8 && self.bound(name).is_none() => {
                let value = const_value(name)?;
                let (_, number) = self.over(&value, depth + 1)?;
                Some((*span, number))
            }
            Node::Paren(inner, _) => self.over(inner, depth),
            Node::Neg { operand, .. } if !self.smallest(operand) => self.over(operand, depth),
            // `0 - 9223372036854775808` is the smallest `i64`, the value that is written.
            Node::Binary {
                op: BinOp::Sub,
                left,
                right,
                ..
            } if matches!(**left, Node::Lit(Literal::Int(0), _)) && self.smallest(right) => None,
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            } => self.over(left, depth).or_else(|| self.over(right, depth)),
            Node::Bitwise {
                op: BitOp::Shl | BitOp::Shr,
                left,
                ..
            } => self.over(left, depth),
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch).or_else(|| last(other)),
            Node::Match { arms, .. } => arms.iter().find_map(|arm| self.over(&arm.body, depth)),
            _ => None,
        }
    }

    /// Whether `node` is the literal 2^63, which a minus before it makes the smallest `i64`.
    pub(super) fn smallest(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.smallest(inner),
            Node::As { expr, span, .. } if self.suffixed(expr, *span) => self.smallest(expr),
            Node::Lit(Literal::Int(n), span) => {
                *n == i64::MIN && wide_number(self.text_at(*span)).is_some()
            }
            _ => false,
        }
    }

    /// Whether the cast at `span` is the type suffix of a literal (`1i64`), not `as`.
    fn suffixed(&self, expr: &Node, span: Span) -> bool {
        matches!(expr, Node::Lit(Literal::Int(_), literal) if literal.start() == span.start()
            && literal.end() < span.end()
            && !self.text_at(Span::new(literal.end(), span.end())).contains("as"))
    }

    /// Refuse `value` at `place` of the type `ty` when a literal over the limit decides it.
    pub(super) fn refuse_over(&mut self, value: &Node, place: &str, ty: &str) {
        if let Some((span, number)) = self.over(value, 0) {
            let message = format!(
                "{place} of type `{ty}` cannot hold the number {number}: the largest `i64` is \
                 9223372036854775807; write `{number}u64` for an unsigned value, or \
                 `{number}u64 as i64` for the `i64` with the same 64 bits"
            );
            self.report(message, span, LITERAL_RANGE_CODE);
        }
    }

    /// `value` of the type `found` goes to a place of the written type `want`.
    pub(super) fn wide_store(&mut self, value: &Node, found: &Ty, want: &TypeAnn, place: &str) {
        if *found == Ty::High && signed_or_narrow(want) && !self.step_kept(value, want) {
            self.refuse_over(value, place, &crate::doc::render_type(want));
        }
    }

    /// `value` goes to a name without a written type that has the type `ty` of its first value.
    pub(super) fn untyped_name(&mut self, value: &Node, found: &Ty, ty: &TypeAnn) {
        self.literal_place(value, ty);
        self.bits_store(value, found, ty, "a variable");
    }

    /// [`Stores::wide_store`] where a hexadecimal, octal or binary literal is a mask: it is written
    /// in the bits of its place, and keeps them.
    pub(super) fn bits_store(&mut self, value: &Node, found: &Ty, want: &TypeAnn, place: &str) {
        if !self.mask(value, 0) && !self.mask_step(value, want) {
            self.wide_store(value, found, want, place);
        }
    }

    fn mask(&self, value: &Node, depth: usize) -> bool {
        match value {
            Node::Paren(inner, _) => self.mask(inner, depth),
            Node::Lit(Literal::Int(_), span) => radix(self.text_at(*span)).is_some(),
            Node::Lit(Literal::Ident(name), _) if depth < 8 && self.bound(name).is_none() => {
                const_value(name).is_some_and(|value| self.mask(&value, depth + 1))
            }
            _ => false,
        }
    }

    /// `value` goes where no type is written: it is computed and kept as an `i64`. A name takes a
    /// literal that stands alone as a `u64`, so `direct` admits it.
    pub(super) fn wide_untyped(&mut self, value: &Node, found: &Ty, place: &str, direct: bool) {
        if *found == Ty::Int && self.steps(value, &TypeAnn::ScalarI64) {
            return;
        }
        let of_name = || match value {
            Node::Lit(Literal::Ident(name), _) if self.bound(name).is_none() => const_value(name),
            _ => None,
        };
        let alone = above_i64(value) || of_name().is_some_and(|value| above_i64(&value));
        if *found == Ty::High && !(direct && alone) {
            self.refuse_over(value, place, "i64");
        }
    }

    /// A whole number over the limit beside a float: also a name that holds it.
    fn beside_float(&mut self, value: &Node, beside: &Ty) {
        if !float(beside) {
            return;
        }
        let of_text = self.over(value, 0).map(|(_, number)| number.into());
        let of_name = || self.constant(value, 0).map(|found| found.number());
        let number = of_text.or_else(of_name);
        if let Some(number) = number.filter(|number| *number > i64::MAX.into()) {
            let message = format!(
                "the whole number {number} beside a float is above the largest `i64`, \
                 9223372036854775807: write the float `{number}.0`"
            );
            self.report(message, value.span(), LITERAL_RANGE_CODE);
        }
    }

    /// The two operands of a binary operator.
    pub(super) fn wide_operands(&mut self, op: BinOp, sides: [(&Node, &Ty); 2]) {
        self.literal_beside(Joined::of(op), sides);
        for at in 0..2 {
            self.beside_float(sides[at].0, sides[1 - at].1);
        }
        // Two values without a type: these give another value when the number is read as signed.
        let ordered = matches!(
            op,
            BinOp::Div | BinOp::Mod | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        );
        for at in 0..2 {
            let ((value, own), (beside, other)) = (sides[at], sides[1 - at]);
            match other {
                Ty::Is(_) if self.open_read(beside) => {}
                // `literal_beside` has judged an equality with fewer bits.
                Ty::Is(ty) | Ty::Free(ty)
                    if matches!(op, BinOp::Eq | BinOp::Ne)
                        && integer(ty).is_some_and(|of| of.bits < 64) => {}
                Ty::Is(ty) | Ty::Free(ty)
                    if !matches!(op, BinOp::Eq | BinOp::Ne) && self.steps(value, ty) => {}
                Ty::Is(ty) | Ty::Free(ty)
                    if !ordered && (self.mask(value, 0) || self.mask_step(value, ty)) => {}
                Ty::Is(ty) | Ty::Free(ty) if !ordered && op != BinOp::Eq => {
                    self.wide_kept(value, own, ty);
                }
                Ty::Is(ty) | Ty::Free(ty) => {
                    self.wide_store(value, own, ty, "an operand beside a value")
                }
                Ty::Int | Ty::High if ordered => {
                    self.wide_untyped(value, own, "an operand beside a constant", false)
                }
                _ => {}
            }
        }
    }

    /// The two operands of `&`, `|`, `^`, `<<` or `>>`. The count of a shift has its own type.
    pub(super) fn bits(&mut self, op: &BitOp, left: &Node, right: &Node) -> Ty {
        let (own, [a, b]) = self.both_sides(left, right);
        self.beside_number([(left, &a), (right, &b)]);
        if let Some(how) = Joined::of_bits(op) {
            self.literal_beside(how, [(left, &a), (right, &b)]);
            for (value, own, other) in [(left, &a, &b), (right, &b, &a)] {
                if let Ty::Is(ty) | Ty::Free(ty) = other {
                    if !self.steps(value, ty) && !self.mask(value, 0) && !self.mask_step(value, ty)
                    {
                        self.wide_kept(value, own, ty);
                    }
                }
            }
        }
        self.bytes_operand(bit_symbol(op), left.span(), &[(left, &a), (right, &b)]);
        self.open_bits(op, own.0.bitwise(op, own.1))
    }

    /// The bounds of a `for` loop. Without a typed bound and with a literal over the limit that
    /// stands alone, the variable is a `u64`, where a bound below zero is no longer below it.
    pub(super) fn wide_range(&mut self, start: (&Node, &Ty), end: (&Node, &Ty)) {
        // A loop counts and compares: beside a typed bound the literal keeps no other value.
        for ((value, own), (beside, other)) in [(start, end), (end, start)] {
            match other {
                Ty::Is(ty) if !self.open_read(beside) => {
                    self.wide_store(value, own, ty, "an operand beside a value");
                }
                _ => {}
            }
        }
        if matches!(start.0, Node::Neg { .. }) && *end.1 == Ty::High && above_i64(end.0) {
            self.refuse_over(end.0, "the end of a loop that starts below zero", "i64");
        }
    }

    /// An argument for a parameter without an integer type of its own: a type parameter, or the
    /// payload of `Some`, `Ok` or `Err` that no written type names.
    pub(super) fn wide_argument(&mut self, value: &Node, found: &Ty, param: Option<&TypeAnn>) {
        if param.is_none_or(|ty| matches!(ty, TypeAnn::Named(_)) && integer(ty).is_none()) {
            self.wide_untyped(
                value,
                found,
                "an argument without a written integer type",
                false,
            );
        }
    }

    /// The literal patterns of an arm against the types `literals` of their places. `open`: the
    /// type of the read does not say how its numbers are meant.
    pub(super) fn wide_pattern(&mut self, arm: &MatchArm, literals: &[(i64, Ty)], open: bool) {
        if !open {
            self.literal_patterns(arm, literals);
        }
        let signed: Vec<(i64, &TypeAnn)> = literals
            .iter()
            .filter_map(|(word, of)| match of {
                Ty::Float => Some((*word, &TypeAnn::ScalarF64)),
                Ty::Is(ty) | Ty::Free(ty) if is_float(ty) => Some((*word, ty)),
                Ty::Is(ty) if !open && signed_or_narrow(ty) => Some((*word, ty)),
                _ => None,
            })
            .collect();
        if signed.is_empty() {
            return;
        }
        let (start, end) = (arm.span.start(), arm.body.span().start());
        let head = self.text_at(Span::new(start, end.max(start))).to_string();
        let bytes = head.as_bytes();
        let (mut at, mut minus, mut quoted) = (0, false, false);
        while at < bytes.len() {
            let byte = bytes[at];
            if quoted {
                at += 1 + usize::from(byte == b'\\');
                quoted = byte != b'"';
                continue;
            }
            if byte.is_ascii_alphanumeric() || byte == b'_' {
                let length = bytes[at..]
                    .iter()
                    .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
                    .count();
                let text = &head[at..at + length];
                let digits: String = text
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || *c == '_')
                    .filter(|c| *c != '_')
                    .collect();
                if let Ok(number) = digits.parse::<u64>() {
                    let limit = i64::MAX as u64 + u64::from(minus);
                    let word = number as i64;
                    let word = if minus { word.wrapping_neg() } else { word };
                    let place = signed.iter().find(|(other, _)| *other == word);
                    if let Some((_, of)) = place.filter(|_| number > limit) {
                        let ty = crate::doc::render_type(of);
                        let number = format!("{}{number}", if minus { "-" } else { "" });
                        let mut message =
                            format!("a pattern of type `{ty}` cannot hold the number {number}");
                        if is_float(of) {
                            message.push_str(&format!(
                                ": a whole pattern is an `i64`; compare with `== {number}.0`"
                            ));
                        }
                        let span = Span::new(start + at, start + at + length);
                        self.report(message, span, LITERAL_RANGE_CODE);
                    }
                }
                at += length;
                minus = false;
                continue;
            }
            quoted = byte == b'"';
            if !byte.is_ascii_whitespace() {
                minus = byte == b'-';
            }
            at += 1;
        }
    }

    /// The type of the cast `expr as ty`, or of a suffixed literal, at `span`.
    pub(super) fn cast_type(&mut self, expr: &Node, ty: &TypeAnn, span: Span) -> Ty {
        let found = self.node(expr, None);
        let ty = canonical(ty);
        self.cast_address(expr, &found, &ty, span);
        if self.suffixed(expr, span) {
            self.wide_store(expr, &found, &ty, "a literal");
        }
        Ty::Is(ty)
    }

    /// A payload refuses a literal outside of its type, as each other place does: `W::In(300)` into
    /// a `u8`, also behind an alias.
    pub(super) fn narrow_payload(&mut self, path: &str, at: usize, value: &Node, param: &Ty) {
        // The alias of the module of the enum, not the one of the same name here.
        let declared = split_enum_variant_path(path)
            .and_then(|(of, variant)| variant_payload_of(&of, &variant))
            .and_then(|types| owners_types(path, &types).get(at).cloned());
        let ty = match (&declared, param) {
            (Some(ty), _) | (None, Ty::Is(ty)) => canonical(ty),
            _ => return,
        };
        self.literal_place(value, &ty);
    }
}
