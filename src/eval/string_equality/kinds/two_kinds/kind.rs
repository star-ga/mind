// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The kind of a value on one way, and whether two ways can give one value.

use super::super::super::facts::Fact;
use super::super::Num;
use crate::ast::{Literal, Node, Span};
use crate::eval::int_types::is_float;

/// How two ways of one value meet.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Meeting {
    /// One value has both kinds.
    One,
    /// A `bool` beside an integer in a name without a type: 0 or 1 until 0.11.
    Truth,
    /// Two integer types of which none holds the other one: right for the numbers that both hold.
    Signs,
    /// Two kinds that the build makes one, until 0.11: the bits of 0 are those of 0.0, and a number that the
    /// integer type beside it does not hold gives its 64 bits.
    Later,
    /// The same for a written number beside a float, where the place is a float too. In the place of an
    /// integer the build reads the bits of the float.
    InFloat,
    /// No value has both kinds.
    Never,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Float,
    Text,
    Truth,
    /// A truth value that std gives as 1 or 0.
    Answer,
    /// A literal: its value, when it is known.
    Written(Option<i64>),
    /// A literal above the largest `i64`.
    Above,
    /// The name of a constant that takes the type of its place (`Decls::const_fact`). It is an integer:
    /// only a written number becomes the float of its place.
    Constant,
    /// The type of an integer.
    Integer(&'static str),
    /// The same for a number that asks for no width (`Num::Bits`): beside a written number it is one
    /// too, and beside each other kind it counts as its type.
    Bits(&'static str),
}

/// Who reads the value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Reader {
    /// A `let` without a type: the value alone says the type of the name.
    Name,
    /// A written type says what the ways become.
    Typed,
    /// The same with a float type: a whole number that is written there is that float.
    Float,
    /// The place of a result, an argument or a field: it has a declared type.
    Placed,
    /// A cast: it has a type, and the build makes no float of a number there. The bits of 0 are 0.0.
    Bare,
    /// A payload, or an argument of a method: the same, and a 0 is no float either.
    Payload,
    /// A part of a tuple or of a list, or an operand of `print`: no type, and no float of a 0 either.
    Part,
    /// An element of an integer type: its own rule refuses a text there.
    Element,
    /// An operator, a condition or a `print` reads the value as it is.
    Other,
}

impl Reader {
    /// The reader of the values that stand in `node`.
    pub(super) fn of(node: &Node) -> Reader {
        match node {
            Node::Let { ann: None, .. } => Reader::Name,
            Node::Let { ann: Some(ty), .. } if is_float(ty) => Reader::Float,
            Node::Let { .. } => Reader::Typed,
            Node::Call { callee, .. } if is_variant(callee) => Reader::Payload,
            Node::MethodCall { .. } => Reader::Payload,
            Node::Return { .. }
            | Node::Call { .. }
            | Node::StructLit { .. }
            | Node::FieldAssign { .. }
            | Node::Assign { .. } => Reader::Placed,
            Node::As { .. } => Reader::Bare,
            Node::Tuple { .. }
            | Node::ArrayLit { .. }
            | Node::IndexAssign { .. }
            | Node::Print { .. } => Reader::Part,
            _ => Reader::Other,
        }
    }

    fn has_type(self) -> bool {
        let placed = matches!(self, Reader::Placed | Reader::Bare | Reader::Payload);
        placed || matches!(self, Reader::Typed | Reader::Float)
    }
}

/// Is `callee` a variant of a built-in sum?
fn is_variant(callee: &str) -> bool {
    matches!(callee.rsplit("::").next(), Some("Some" | "Ok" | "Err"))
}

/// Is `node` a number as it is written, with its minus? `true` is 1 here, as in the build.
pub(super) fn is_written(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_written(inner),
        Node::Neg { operand, .. } => matches!(**operand, Node::Lit(Literal::Int(_), _)),
        node => matches!(node, Node::Lit(Literal::Int(_), _)),
    }
}

/// Is the integer type `name` signed, and how many bits has it?
fn shape(name: &str) -> (bool, u32) {
    let bits = name[1..].parse().unwrap_or(64);
    (name.starts_with('i'), bits)
}

/// Has a value with one of the two integer types a meaning where `at` reads it?
///
/// A type that holds each value of both is right for each reader, and the build widens two of 32 bits
/// each by its own sign. Of two others a name has no type. Below 64 bits the build widens both. A
/// `u64` beside a signed one is read without a sign, unless its place has a type.
fn integers_meet(a: &str, b: &str, at: Reader) -> bool {
    let ((a, wide), (b, other)) = (shape(a), shape(b));
    let holds = a == b || if a { wide > other } else { other > wide };
    holds
        || match (wide.max(other), wide.min(other)) {
            (32, 32) => true,
            _ if at == Reader::Name => false,
            (64, 64) => matches!(at, Reader::Typed | Reader::Float),
            (64, _) => at.has_type(),
            _ => true,
        }
}

impl Kind {
    pub(super) fn of(fact: &Fact) -> Option<Kind> {
        if !fact.by().is_own() {
            return None;
        }
        Some(match (fact, fact.width()) {
            (Fact::Str(_), _) => Kind::Text,
            (_, Num::Float | Num::Is("f32" | "f64")) => Kind::Float,
            (_, Num::Is("bool")) => Kind::Truth,
            (_, Num::Literal(low, high)) => Kind::Written((low == high).then_some(low)),
            (_, Num::Is(name)) if name.starts_with(['i', 'u']) => Kind::Integer(name),
            (_, Num::Bits(name)) => Kind::Bits(name),
            _ => return None,
        })
    }

    pub(super) fn name(self) -> String {
        match self {
            Kind::Float => "a float".to_string(),
            Kind::Text => "a text".to_string(),
            Kind::Truth | Kind::Answer => "a `bool`".to_string(),
            Kind::Integer(name) | Kind::Bits(name) if name.starts_with('u') => {
                format!("a `{name}`")
            }
            Kind::Integer(name) | Kind::Bits(name) => format!("an `{name}`"),
            Kind::Written(Some(n)) => format!("the number {n}"),
            Kind::Written(None) | Kind::Above | Kind::Constant => "an integer".to_string(),
        }
    }

    /// Is this a number without a fraction?
    pub(super) fn is_whole(self) -> bool {
        matches!(
            self,
            Kind::Written(_) | Kind::Above | Kind::Constant | Kind::Integer(_) | Kind::Bits(_)
        )
    }

    /// How a value of this kind meets one of the kind `other`, where `at` reads it.
    fn meets(self, other: Kind, at: Reader) -> Meeting {
        let never = |meets: bool| if meets { Meeting::One } else { Meeting::Never };
        let typed = |kind| match kind {
            Kind::Bits(name) => Kind::Integer(name),
            kind => kind,
        };
        let one_way = |a: Kind, b: Kind| match (typed(a), typed(b)) {
            _ if matches!((a, b), (Kind::Bits(_), Kind::Written(_))) => Meeting::One,
            (Kind::Float, b) => never(b == Kind::Float),
            (Kind::Text, _) if at == Reader::Element => Meeting::One,
            (Kind::Text, b) => never(matches!(b, Kind::Text | Kind::Written(Some(0)))),
            (Kind::Truth, Kind::Written(Some(0 | 1)) | Kind::Answer) => Meeting::One,
            (Kind::Truth, b) if at == Reader::Name && b.is_whole() => Meeting::Truth,
            (Kind::Integer(a), Kind::Integer(b)) if !integers_meet(a, b, at) => Meeting::Signs,
            (Kind::Integer(name), Kind::Written(Some(n))) => {
                let wide = at.has_type() || at != Reader::Name && shape(name).1 < 64;
                never(wide || Num::Is(name).holds(n, n))
            }
            (Kind::Integer(name), Kind::Above) => {
                never(at.has_type() || shape(name) == (false, 64))
            }
            _ => Meeting::One,
        };
        match one_way(self, other) {
            Meeting::One => one_way(other, self),
            found => found,
        }
    }
}

/// One end that gives the value.
pub(super) struct Way {
    /// The kind of the value, or of each payload of a sum with its place.
    kinds: Vec<(usize, Kind)>,
    /// The payload of an `Option` or a `Result`: the build makes it a float beside one.
    pub(super) payload: bool,
    /// For a constant: is it 0 or more?
    pub(super) sign: Option<bool>,
    /// Is it a number as the program writes it, and an `i64` whose bits are those of 0.0?
    pub(super) written: bool,
    pub(super) zero: bool,
    pub(super) at: Span,
}

impl Way {
    pub(super) fn of(fact: &Fact, at: Span) -> Way {
        let parts = match fact {
            Fact::Sum(ok, err, _) => vec![(1, &**ok), (2, &**err)],
            Fact::Tuple(parts, _) => (3..).zip(parts).collect(),
            fact => vec![(0, fact)],
        };
        let kinds = parts.into_iter();
        let kinds = kinds.filter_map(|(part, fact)| Some((part, Kind::of(fact)?)));
        // Of the parts of a tuple only two integer types are judged here.
        let kinds = kinds
            .filter(|(part, kind)| *part < 3 || matches!(kind, Kind::Integer(_) | Kind::Bits(_)));
        Way {
            kinds: kinds.collect(),
            payload: false,
            sign: None,
            written: false,
            zero: false,
            at,
        }
    }

    /// The value has the one kind `kind`.
    pub(super) fn is(&mut self, kind: Kind) {
        self.kinds = vec![(0, kind)];
    }

    pub(super) fn kinds(&self) -> impl Iterator<Item = Kind> + '_ {
        self.kinds.iter().map(|(_, kind)| *kind)
    }

    /// The kinds of this way and of `other` that meet as `how` says.
    pub(super) fn meeting(&self, other: &Way, at: Reader, how: Meeting) -> Option<(Kind, Kind)> {
        self.kinds.iter().find_map(|(part, kind)| {
            let (_, beside) = other.kinds.iter().find(|(at, _)| at == part)?;
            let float = [*kind, *beside].contains(&Kind::Float);
            let text = [*kind, *beside].contains(&Kind::Text);
            // The build makes a payload the float that stands beside it.
            if float && !text && (*part > 0 || self.payload || other.payload) {
                return None;
            }
            let met = match kind.meets(*beside, at) {
                Meeting::Signs => self.signs((*kind, *beside), other, at),
                met => met,
            };
            let met = match met {
                Meeting::Never => self.until_later((*kind, *beside), other, at),
                met => met,
            };
            (met == how).then_some((*kind, *beside))
        })
    }

    /// Does the build give two kinds that are never one the value of 0.10.8, where `at` reads it?
    fn until_later(&self, (kind, beside): (Kind, Kind), other: &Way, at: Reader) -> Meeting {
        let number = match (kind, beside) {
            (Kind::Float, _) => other,
            (_, Kind::Float) => self,
            _ if kind.is_whole() && beside.is_whole() => return Meeting::Later,
            _ => return Meeting::Never,
        };
        match at {
            // A calculation is no such number: the build reads its bits.
            Reader::Float if number.written => Meeting::One,
            Reader::Float if number.zero => Meeting::Later,
            Reader::Typed | Reader::Placed if number.written || number.zero => Meeting::InFloat,
            Reader::Name | Reader::Other | Reader::Bare if number.zero => Meeting::Later,
            _ => Meeting::Never,
        }
    }

    /// A constant of 0 or more is right beside a `u64`, and one below 0 in a name without a type is not.
    fn signs(&self, (kind, beside): (Kind, Kind), other: &Way, at: Reader) -> Meeting {
        let signed = |kind: Kind| matches!(kind, Kind::Integer(name) if shape(name).0);
        let constant = match signed(kind) {
            true => self.sign,
            false => other.sign.filter(|_| signed(beside)),
        };
        match constant {
            Some(true) => Meeting::One,
            Some(false) if at == Reader::Name => Meeting::Never,
            _ => Meeting::Signs,
        }
    }
}
