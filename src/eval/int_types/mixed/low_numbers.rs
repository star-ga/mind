// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that is known to be below 0 beside an unsigned value: `u == -1`, `u != END` with
//! `const END = -1`, and the pattern `-1`. Each has one answer for every value, and the 64 bits of
//! such a number are those of a large one, which a program that asks so may mean. All are refused.
//!
//! The parser keeps the 64 bits of a number pattern and not its sign, so `-1` and
//! 18446744073709551615 are one pattern of a `u64`. The text says which one is written: the typer
//! notes each pattern whose word is below 0 beside an unsigned value, and the numbers of its arm
//! are read here.
// deferred: the text is not asked any more when a pattern keeps its sign.

use std::collections::BTreeSet;

use super::{State, noted, unsigned_name};
use crate::ast::{BinOp, Literal, MatchArm, Module, Node, Pattern, Span};
use crate::eval::int_types::LowRead;
use crate::eval::int_types::lowering::constants;
use crate::eval::int_types::ty::Ty;
use crate::type_checker::nerve_walk::any;

/// What the typer finds, and the arm that it reads, with the count of the numbers of its pattern
/// before the next one.
#[derive(Default)]
pub(crate) struct Low {
    arm: Option<(Span, usize)>,
    /// The arm, which of its numbers it is, and the type of the matched value.
    patterns: Vec<(Span, usize, String)>,
    equal: Vec<LowNumber>,
}

/// A refused place, with the type of the unsigned value.
#[derive(Clone, PartialEq)]
pub(crate) struct LowNumber {
    pub(crate) span: Span,
    pub(crate) ty: String,
    /// The number of a comparison; `None` for a pattern.
    pub(crate) number: Option<Span>,
    /// What 0.10.8 did with it.
    pub(crate) read: LowRead,
}

impl Low {
    /// `==` or `!=` at `span` compares an unsigned value with the number at `number`.
    pub(super) fn equal(&mut self, span: Span, number: Span, ty: String, read: LowRead) {
        let number = Some(number);
        self.equal.push(LowNumber {
            span,
            ty,
            number,
            read,
        });
    }
}

impl State {
    pub(crate) fn enter_arm(&mut self, arm: &MatchArm) {
        self.low.arm = Some((arm.span, 0));
    }

    /// The typer comes to the pattern `literal` beside a value of the type `of`.
    pub(crate) fn number_pattern(&mut self, literal: &Literal, of: &Ty) {
        let Some((arm, at)) = &mut self.low.arm else {
            return;
        };
        if !matches!(literal, Literal::Int(_) | Literal::Float(_)) {
            return;
        }
        if let (Literal::Int(..0), Some(ty)) = (literal, unsigned_name(of)) {
            self.low.patterns.push((*arm, *at, ty));
        }
        *at += 1;
    }
}

fn is_low(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Literal(Literal::Int(number)) => *number < 0,
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().any(is_low)
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, part)| is_low(part)),
        _ => false,
    }
}

/// Can `node` be a number below 0? A name is one when it is a constant, of `own` or of another
/// module: with a walk over each comparison of two names every function was typed a second time.
fn may_be_low(node: &Node, own: &BTreeSet<&str>) -> bool {
    match node {
        Node::Paren(inner, _) => may_be_low(inner, own),
        Node::Neg { .. } => true,
        Node::Lit(Literal::Ident(name), _) | Node::FieldAccess { field: name, .. } => {
            let bare = name.rsplit('.').next().unwrap_or(name);
            let upper = bare.starts_with(|first: char| first.is_ascii_uppercase());
            upper || own.contains(bare) || crate::ir::module_const_value(bare).is_some()
        }
        _ => false,
    }
}

/// Is `node` a number below 0 or a name that starts with a capital, on one side of a comparison, or a
/// `match` on such a number? The function around it was checked in 0.10.8 too.
fn is_seen(node: &Node) -> bool {
    fn side(node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => side(inner),
            Node::Neg { .. } => true,
            Node::Lit(Literal::Ident(name), _) | Node::FieldAccess { field: name, .. } => {
                let bare = name.rsplit('.').next().unwrap_or(name);
                bare.starts_with(|first: char| first.is_ascii_uppercase())
            }
            _ => false,
        }
    }
    match node {
        Node::Match { arms, .. } => arms.iter().any(|arm| is_low(&arm.pattern)),
        Node::Binary {
            op: BinOp::Eq | BinOp::Ne,
            left,
            right,
            ..
        } => side(left) || side(right),
        _ => false,
    }
}

/// Each number of the pattern at the start of `text`: its place there, and whether a `-` stands
/// before it. The words `true` and `false` and a character are numbers too.
fn numbers(text: &str) -> Vec<(usize, usize, bool)> {
    let bytes = text.as_bytes();
    let word = |from: usize| {
        let more = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.');
        from + bytes[from..].iter().take_while(|b| more(b)).count()
    };
    let (mut all, mut at, mut minus) = (Vec::new(), 0, None);
    while at < bytes.len() && !text[at..].starts_with("=>") {
        let end = match bytes[at] {
            b'0'..=b'9' => {
                let end = word(at);
                all.push((minus.unwrap_or(at), end, minus.is_some()));
                end
            }
            b'"' | b'\'' => {
                let quote = bytes[at];
                let mut end = at + 1;
                while end < bytes.len() && bytes[end] != quote {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                if quote == b'\'' {
                    all.push((at, end + 1, false));
                }
                end + 1
            }
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let end = word(at);
                match &text[at..end] {
                    "if" => return all,
                    "true" | "false" => all.push((at, end, false)),
                    _ => {}
                }
                end
            }
            b if b.is_ascii() => at + 1,
            _ => at + text[at..].chars().next().map_or(1, char::len_utf8),
        };
        minus = match bytes[at] {
            b'-' => Some(at),
            b if b.is_ascii_whitespace() => minus,
            _ => None,
        };
        at = end;
    }
    all
}

/// Each number of `module` that is known to be below 0 beside an unsigned value, in a comparison
/// for equality or in a pattern. `code` is the source without its comments.
pub(crate) fn low_numbers(module: &Module, code: &dyn Fn() -> String) -> Vec<LowNumber> {
    let mut own = Vec::new();
    constants(&module.items, &mut own);
    let own = own.iter().map(|(name, ..)| name.as_str()).collect();
    let asks = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().any(|arm| is_low(&arm.pattern)),
        Node::Binary {
            op: BinOp::Eq | BinOp::Ne,
            left,
            right,
            ..
        } => may_be_low(left, &own) || may_be_low(right, &own),
        _ => false,
    };
    // Only such a module is typed here: every other one pays for this walk alone.
    if !module.items.iter().any(|item| any(item, &asks)) {
        return Vec::new();
    }
    let asked = |at: usize| any(&module.items[at], &asks);
    let Low {
        patterns,
        equal: mut places,
        ..
    } = noted(module, &asked, State::default()).low;
    if !patterns.is_empty() {
        let code = code();
        places.extend(patterns.into_iter().filter_map(|(arm, nth, ty)| {
            let all = numbers(code.get(arm.start()..arm.end())?);
            let (start, end, minus) = *all.get(nth)?;
            let span = Span::new(arm.start() + start, arm.start() + end);
            minus.then_some(LowNumber {
                span,
                ty,
                number: None,
                read: LowRead::Refused,
            })
        }));
    }
    for place in places.iter_mut().filter(|one| one.read == LowRead::Unseen) {
        let holds = |item: &&Node| {
            let at = item.span();
            at.start() <= place.span.start() && place.span.end() <= at.end()
        };
        let seen = (module.items.iter().filter(holds)).any(|item| any(item, &is_seen));
        place.read = if seen {
            LowRead::Refused
        } else {
            LowRead::Number
        };
    }
    places.sort_by_key(|place| (place.span.start(), place.span.end()));
    places.dedup();
    places
}

#[cfg(test)]
mod tests {
    use super::numbers;

    #[test]
    fn the_numbers_of_a_pattern_are_read_with_their_signs() {
        let of = |text: &str| {
            let all = numbers(text).into_iter();
            all.map(|(from, to, minus)| (text[from..to].to_string(), minus))
                .collect::<Vec<_>>()
        };
        let one = |text: &str, minus| vec![(text.to_string(), minus)];
        assert_eq!(of("-1 => 2"), one("-1", true));
        assert_eq!(of("- 0x1F if n > -3 => 2"), one("- 0x1F", true));
        assert_eq!(
            of("18446744073709551615 => -1"),
            one("18446744073709551615", false)
        );
        assert_eq!(of("E::A1 => 1"), Vec::new());
        assert_eq!(of("\"-1 => \" => 1"), Vec::new());
        assert_eq!(of("true => -1"), one("true", false));
        let two = vec![("-1".to_string(), true), ("7".to_string(), false)];
        assert_eq!(of("(-1, Some(7)) => 1"), two);
        assert_eq!(of("P { a: -1, b2: 7 } => 1"), two);
        assert_eq!(
            of("('-', -1) => 1"),
            [("'-'".to_string(), false), ("-1".to_string(), true)]
        );
    }
}
