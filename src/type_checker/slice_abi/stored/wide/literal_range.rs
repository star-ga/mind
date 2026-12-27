// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A literal is never cut: one outside the range of its type is E2408.
//!
//! A literal has the type of its place, or of the value beside it. A minus before it is a part of
//! it. In a place, a hexadecimal, octal or binary literal writes bits: `0xFF` stands in an `i8`,
//! and `0x1FF` does not. Beside a value it is the number that it writes.
//!
//! An operand beside 32 bits has a wider type of its own (`p + 3000000000` is an `i64`), so it
//! loses nothing: only a comparison with it is refused, which could have one answer only. Beside
//! 64 bits `wide_operands` decides, and `number_below_zero` for a number below zero.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::Stores;
use super::super::types::{Integer, Ty, integer};
use super::LITERAL_RANGE_CODE;
use crate::ast::{BinOp, BitOp, Literal, MatchArm, Node, Span, TypeAnn};
use crate::diagnostics::NARROWING_CODE;
use crate::doc::render_type;
use crate::opt::fold::const_int;

/// The number of a whole literal, with its minus.
struct Whole {
    number: i128,
    /// The bits that a radix literal without a minus writes.
    bits: bool,
}

fn whole(node: &Node, src: &str) -> Option<Whole> {
    match node {
        Node::Paren(inner, _) => whole(inner, src),
        Node::Neg { operand, .. } => whole(operand, src).map(|of| Whole {
            number: -of.number,
            bits: false,
        }),
        // The parser keeps the 64 bits of a literal above the largest `i64`.
        Node::Lit(Literal::Int(word), span) => {
            let text = src.get(span.start()..span.end()).unwrap_or_default();
            let digits = text.strip_prefix('0').and_then(|rest| rest.chars().next());
            Some(Whole {
                number: (*word as u64).into(),
                bits: digits.is_some_and(|mark| mark.is_ascii_alphabetic()),
            })
        }
        _ => None,
    }
}

/// The value that `Some(x).unwrap()`, `Ok(x).unwrap()` or `Err(x).unwrap_err()` gives: `x`.
fn taken(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => taken(inner),
        Node::MethodCall {
            receiver, method, ..
        } => match &**receiver {
            Node::Call { callee, args, .. } => match (&method[..], &callee[..], &args[..]) {
                ("unwrap", "Some" | "Ok", [value]) | ("unwrap_err", "Err", [value]) => taken(value),
                _ => node,
            },
            _ => node,
        },
        _ => node,
    }
}

fn limits(of: Integer) -> (i128, i128) {
    let top = 1i128 << (of.bits - u32::from(of.signed));
    (if of.signed { -top } else { 0 }, top - 1)
}

/// Why the type `ty` does not hold `number`, and what to write.
fn outside(number: i128, of: Integer, ty: &str) -> Option<String> {
    let (low, high) = limits(of);
    if (low..=high).contains(&number) {
        return None;
    }
    let suffix = if number > i64::MAX.into() { "u64" } else { "" };
    Some(format!(
        "the literal {number} is outside the range of `{ty}`, {low} to {high}: write a number of \
         that range, a wider type, or `{number}{suffix} as {ty}` for its low {} bits",
        of.bits
    ))
}

/// The fault of the literal `node` in a place of the type `ty`, with the words for it.
pub(crate) fn place_fault(node: &Node, ty: &TypeAnn, src: &str) -> Option<String> {
    let (node, name) = (taken(node), render_type(ty));
    if let Some(number) = past_f32(node, ty) {
        return Some(format!(
            "the literal {number:e} is outside the range of `{name}`: the largest finite value is \
             3.4028235e38; write a number of that range, or use `f64`"
        ));
    }
    let of = integer(ty)?;
    let found = whole(node, src)?;
    if found.bits && found.number < 1i128 << of.bits {
        return None;
    }
    outside(found.number, of, &name)
}

/// The value of a calculation of literals only, or the first step of it that `of` does not hold.
fn steps(node: &Node, of: Integer, src: &str) -> Option<Result<i128, i128>> {
    let value = match node {
        Node::Paren(inner, _) => return steps(inner, of, src),
        Node::Binary {
            op, left, right, ..
        } => {
            let (left, right) = (steps(left, of, src)?, steps(right, of, src)?);
            let (Ok(a), Ok(b)) = (left, right) else {
                return Some(left.and(right));
            };
            match op {
                BinOp::Add => a.checked_add(b)?,
                BinOp::Sub => a.checked_sub(b)?,
                BinOp::Mul => a.checked_mul(b)?,
                BinOp::Div => a.checked_div(b)?,
                _ => return None,
            }
        }
        _ => return whole(node, src).map(|of| Ok(of.number)),
    };
    let (low, high) = limits(of);
    Some(if (low..=high).contains(&value) {
        Ok(value)
    } else {
        Err(value)
    })
}

/// A float literal for the type `ty` that is finite, and whose nearest `f32` is not.
fn past_f32(node: &Node, ty: &TypeAnn) -> Option<f64> {
    let f32 =
        matches!(ty, TypeAnn::ScalarF32) || matches!(ty, TypeAnn::Named(name) if name == "f32");
    match node {
        Node::Paren(inner, _) => past_f32(inner, ty),
        Node::Neg { operand, .. } => past_f32(operand, ty).map(|number| -number),
        Node::Lit(Literal::Float(number), _) if f32 && number.is_finite() => {
            (!(*number as f32).is_finite()).then_some(*number)
        }
        _ => None,
    }
}

/// Call `each` for each value that `node` can give.
fn values<'n>(node: &'n Node, each: &mut dyn FnMut(&'n Node)) {
    match node {
        Node::Paren(inner, _) => values(inner, each),
        Node::Block { stmts, .. } => stmts.last().into_iter().for_each(|tail| values(tail, each)),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => {
            let tails = [then_branch.last(), other.last()];
            tails
                .into_iter()
                .flatten()
                .for_each(|tail| values(tail, each));
        }
        Node::Match { arms, .. } => arms.iter().for_each(|arm| values(&arm.body, each)),
        _ => each(node),
    }
}

/// An operator whose operands are one type, and what a number outside of that type does there.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Joined {
    Compared,
    Calculated,
    Bits,
}

impl Joined {
    pub(super) fn of(op: BinOp) -> Joined {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => Joined::Calculated,
            _ => Joined::Compared,
        }
    }

    pub(super) fn of_bits(op: &BitOp) -> Option<Joined> {
        (!matches!(op, BitOp::Shl | BitOp::Shr)).then_some(Joined::Bits)
    }
}

impl Stores<'_> {
    /// Refuse the literal `value` in a place of the type `ty` that does not hold it.
    pub(in super::super) fn literal_place(&mut self, value: &Node, ty: &TypeAnn) {
        if let Some(message) = place_fault(value, ty, self.src) {
            self.report(message, value.span(), LITERAL_RANGE_CODE);
        } else if let Some(of) = integer(ty) {
            if let Some(Err(number)) = steps(value, of, self.src) {
                let ((low, high), name) = (limits(of), render_type(ty));
                let message = format!(
                    "a step of this calculation gives {number}, outside the range of `{name}`, \
                     {low} to {high}: the place keeps the low {} bits; write `(..) as {name}` to \
                     say so, a later release refuses it without the cast",
                    of.bits
                );
                self.report(message, value.span(), NARROWING_CODE);
            }
        }
    }

    /// Refuse a literal, or a calculation of literals only, that the type of the value beside it
    /// does not hold.
    pub(super) fn literal_beside(&mut self, how: Joined, sides: [(&Node, &Ty); 2]) {
        for at in 0..2 {
            let ((value, _), (beside, of)) = (sides[at], sides[1 - at]);
            let (Ty::Is(ty) | Ty::Free(ty)) = of else {
                continue;
            };
            // These have 64 bits, whatever type is known of them.
            if self.counts(beside) || self.open_read(beside) || self.widthless(beside) {
                continue;
            }
            let mut found = Vec::new();
            values(value, &mut |node| found.push(node));
            for node in found {
                if let Some(message) = beside_fault(how, node, ty, self.src) {
                    self.report(message, node.span(), LITERAL_RANGE_CODE);
                }
            }
        }
    }

    /// The literals `found` of the pattern of `arm`, each with the type of its place.
    pub(super) fn literal_patterns(&mut self, arm: &MatchArm, found: &[(i64, Ty)]) {
        for (word, of) in found {
            let (Ty::Is(ty) | Ty::Free(ty)) = of else {
                continue;
            };
            // The word of a literal above the largest `i64` is negative: 64 bits do not decide.
            let fault = integer(ty).filter(|of| of.bits < 64);
            let fault = fault.and_then(|of| outside((*word).into(), of, &render_type(ty)));
            if let Some(message) = fault {
                self.report(message, head(arm), LITERAL_RANGE_CODE);
            }
        }
    }
}

/// The place of the pattern of `arm`.
fn head(arm: &MatchArm) -> Span {
    let end = match &arm.guard {
        Some(guard) => guard.span().start(),
        None => arm.body.span().start(),
    };
    Span::new(arm.span.start(), end.max(arm.span.start()))
}

fn beside_fault(how: Joined, node: &Node, ty: &TypeAnn, src: &str) -> Option<String> {
    if past_f32(node, ty).is_some() {
        return place_fault(node, ty, src);
    }
    let of = integer(ty)?;
    if of.bits == 64 || of.bits == 32 && how != Joined::Compared {
        return None;
    }
    let found = whole(node, src).or_else(|| {
        let number = const_int(node)?.into();
        Some(Whole {
            number,
            bits: false,
        })
    })?;
    if how == Joined::Bits && found.bits && found.number < 1i128 << of.bits {
        return None;
    }
    outside(found.number, of, &render_type(ty))
}
