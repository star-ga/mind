// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The kind of a value on one way, and whether two ways can give one value.

use super::super::super::facts::Fact;
use super::super::Num;
use crate::ast::{Node, Span};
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
            Node::Return { .. }
            | Node::Call { .. }
            | Node::MethodCall { .. }
            | Node::StructLit { .. }
            | Node::FieldAssign { .. }
            | Node::Assign { .. }
            | Node::As { .. } => Reader::Placed,
            _ => Reader::Other,
        }
    }

    fn has_type(self) -> bool {
        matches!(self, Reader::Typed | Reader::Float | Reader::Placed)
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
            (Kind::Float, Kind::Written(_) | Kind::Above) => never(at == Reader::Float),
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
            (met == how).then_some((*kind, *beside))
        })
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
