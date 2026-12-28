// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a fact says beside its shape: the type of a number, which of `Option` and `Result` a sum is,
//! and whether the value is the one of a reference or of a type parameter.
//!
//! The comparison by parts (see [`super::parts`]) and the place of a plain enum in a narrow type
//! (see [`super::borders`]) read this. Two facts that differ in it
//! alone are equal for every other decision of the pass, so an [`Aside`] is equal to each other
//! one.

pub(super) mod fixed_numbers;
pub(crate) mod number_class;
pub(super) mod two_kinds;

use super::borders::{address_sum, is_text, plain};
use super::facts::{Decls, Env, Fact};
use super::parts::is_unit;
use super::slots::is_record;
use crate::ast::{BinOp, BitOp, Node};
use crate::type_checker::binop_display;

/// Scalar type names: no value of these types is a string.
pub(super) const SCALAR_NAMES: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "bool", "usize", "isize",
    "char", "()",
];

/// A note on a fact that takes no part in its equality.
#[derive(Clone, Copy, Debug)]
pub(super) struct Aside<T>(pub(super) T);

impl<T> PartialEq for Aside<T> {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl<T> Eq for Aside<T> {}

/// The type of a number, a `bool` or unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Num {
    /// The pass did not establish it.
    Open,
    /// An integer literal between these two values: it takes the type of its place.
    Literal(i64, i64),
    /// A float literal.
    Float,
    /// One of `SCALAR_NAMES`.
    Is(&'static str),
    /// The address of a struct or of a part of one, in an integer of 64 bits.
    Address,
    /// No value; `true` for the one of a statement, which the build does not give as a unit.
    NoValue(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Family {
    Open,
    Option,
    Result,
}

/// Whose value a value is; of two that meet in one place the later one here stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum By {
    Itself,
    /// An integer that a function of std reads out of a list or a map: perhaps the place of a
    /// variant (see [`super::written_numbers`]).
    Kept,
    /// The unit of a block that ends in the call of a function without a value.
    Block,
    /// The result of a function that declares none.
    Learned,
    /// The call of a function of another module without a value, which may end the program.
    Elsewhere,
    Reference,
    /// The value of one path, beside another one that gives none.
    Path,
    /// The result of a function that gives no value on some path.
    Partial,
    /// A type parameter that some calls give a record or an enum, and others another value. The body
    /// is one for all calls, and it compares one type.
    Parameter,
}

impl By {
    /// The mark of a value that is one of two: what only one path reads out of a list is no value
    /// of a list.
    pub(super) fn join(self, other: By) -> By {
        match self.max(other) {
            By::Kept => self.min(other),
            by => by,
        }
    }

    /// Is it the value of its own place, or of a reference or a list that the program reads there?
    pub(super) fn is_own(self) -> bool {
        matches!(self, By::Itself | By::Kept | By::Reference)
    }
}

impl Num {
    /// An integer without a declared type whose value is not known.
    pub(super) const WIDE: Num = Num::Literal(i64::MIN, i64::MAX);

    pub(super) fn is_float(self) -> bool {
        matches!(self, Num::Float | Num::Is("f32" | "f64"))
    }

    /// Has a number of this type the 64 bits of an address?
    pub(super) fn is_wide(self) -> bool {
        matches!(
            self,
            Num::Open | Num::Address | Num::Is("i64" | "u64" | "usize" | "isize")
        )
    }

    /// The largest number that a place of this type holds, where the places of an enum can pass it.
    pub(super) fn most(self) -> i64 {
        match self {
            Num::Is("bool") => 1,
            Num::Is("i8") => i8::MAX.into(),
            Num::Is("u8") => u8::MAX.into(),
            Num::Is("i16") => i16::MAX.into(),
            Num::Is("u16") => u16::MAX.into(),
            _ => i64::MAX,
        }
    }

    /// Can a value of this type be `low` and `high`?
    pub(super) fn holds(self, low: i64, high: i64) -> bool {
        let (least, most) = match self {
            Num::Is("i8") => (i8::MIN.into(), i8::MAX.into()),
            Num::Is("i16") => (i16::MIN.into(), i16::MAX.into()),
            Num::Is("i32") => (i32::MIN.into(), i32::MAX.into()),
            Num::Is("u8") => (0, u8::MAX.into()),
            Num::Is("u16") => (0, u16::MAX.into()),
            Num::Is("u32") => (0, u32::MAX.into()),
            Num::Is("u64") => (0, i64::MAX),
            Num::Is("i64" | "usize" | "isize") => (i64::MIN, i64::MAX),
            _ => return false,
        };
        least <= low && high <= most
    }

    /// The type of the arithmetic result of `self` and `other`.
    pub(super) fn arithmetic(self, other: Num) -> Num {
        match self.join(other) {
            Num::Literal(..) => Num::WIDE,
            kind => kind,
        }
    }

    /// The type of a value that has the type `self` or `other`; a literal takes the other one.
    pub(super) fn join(self, other: Num) -> Num {
        match (self, other) {
            (a, b) if a == b => a,
            (Num::Address, to) | (to, Num::Address) if !matches!(to, Num::NoValue(_)) => to,
            (Num::Literal(a, b), Num::Literal(c, d)) => Num::Literal(a.min(c), b.max(d)),
            (Num::Literal(low, high), to) | (to, Num::Literal(low, high))
                if to.holds(low, high) =>
            {
                to
            }
            (Num::Float, to) | (to, Num::Float) if to.is_float() => to,
            (Num::NoValue(a), Num::NoValue(b)) => Num::NoValue(a || b),
            _ => Num::Open,
        }
    }
}

/// Is `symbol` arithmetic of two arrays of floats with a length in their type? It is emitted
/// element by element, and the result is an array too.
pub(super) fn has_float_arrays<'a>(
    symbol: &str,
    operands: impl IntoIterator<Item = &'a Fact>,
) -> bool {
    let floats = |fact: &Fact| matches!(fact, Fact::Elems(of, Aside(false)) if of.num().is_float());
    matches!(symbol, "+" | "-" | "*" | "/")
        && operands.into_iter().filter(|f| floats(f)).count() == 2
}

impl Family {
    /// Is one an `Option` and the other a `Result`?
    pub(super) fn is_other(self, other: Family) -> bool {
        self != other && self != Family::Open && other != Family::Open
    }

    pub(super) fn join(self, other: Family) -> Family {
        if self == other { self } else { Family::Open }
    }
}

impl Fact {
    /// A number whose type is not known.
    pub(super) const NUMBER: Fact = Fact::NotStr(Aside((Num::Open, By::Itself)));
    pub(super) const UNIT: Fact = Fact::NotStr(Aside((Num::NoValue(false), By::Itself)));
    pub(super) const NOTHING: Fact = Fact::NotStr(Aside((Num::NoValue(true), By::Itself)));
    pub(super) const STR: Fact = Fact::Str(Aside(By::Itself));

    pub(super) fn number(kind: Num) -> Fact {
        Fact::NotStr(Aside((kind, By::Itself)))
    }

    pub(super) fn sum(ok: Fact, err: Fact, family: Family) -> Fact {
        Fact::Sum(Box::new(ok), Box::new(err), Aside((family, By::Itself)))
    }

    pub(super) fn tuple(parts: impl Iterator<Item = Fact>) -> Fact {
        Fact::Tuple(parts.collect(), Aside(By::Itself))
    }

    /// Whose value this is. A value of another kind has no comparison by parts, so nothing asks.
    pub(super) fn by(&self) -> By {
        match self {
            Fact::Str(by) | Fact::Enum(_, by) | Fact::Tuple(_, by) => by.0,
            Fact::NotStr(kind) => kind.0.1,
            Fact::Sum(_, _, family) => family.0.1,
            _ => By::Itself,
        }
    }

    /// Is this a call that gives no value and may end the program?
    pub(super) fn is_elsewhere(&self) -> bool {
        self.by() == By::Elsewhere
    }

    /// The fact of a block with these statements that give `self`. The build gives a unit for one that ends
    /// in a call without a value, and the last number for one that ends in another statement.
    pub(super) fn of_block(self, stmts: &[Node]) -> Fact {
        match stmts.last() {
            Some(Node::Print { .. }) => Fact::UNIT.marked(By::Block),
            Some(Node::Call { .. }) if self.num() == Num::NoValue(false) => self.marked(By::Block),
            _ => self,
        }
    }

    /// This fact for a value of `by`.
    pub(super) fn marked(self, by: By) -> Fact {
        let by = by.max(self.by());
        match self {
            Fact::Str(_) => Fact::Str(Aside(by)),
            Fact::Enum(name, _) => Fact::Enum(name, Aside(by)),
            Fact::Tuple(parts, _) => Fact::Tuple(parts, Aside(by)),
            Fact::NotStr(kind) => Fact::NotStr(Aside((kind.0.0, by))),
            Fact::Sum(ok, err, family) => Fact::Sum(ok, err, Aside((family.0.0, by))),
            fact => fact,
        }
    }

    pub(super) fn is_number(&self) -> bool {
        matches!(self, Fact::NotStr(_))
    }

    /// The type of this number; `Open` for another value.
    pub(super) fn num(&self) -> Num {
        match self {
            Fact::NotStr(kind) => kind.0.0,
            _ => Num::Open,
        }
    }

    /// The fact of a binding: a literal has its own type there.
    pub(super) fn settled(self) -> Fact {
        let part = |fact: Box<Fact>| Box::new(fact.settled());
        match self {
            // What `s.contains(k)` gives stays a truth value: `let found = ..; if found { }`.
            Fact::NotStr(Aside((Num::Literal(0, 1), _))) => self,
            Fact::NotStr(Aside((Num::Literal(..), by))) => Fact::number(Num::Is("i64")).marked(by),
            Fact::NotStr(Aside((Num::Float, by))) => Fact::number(Num::Is("f64")).marked(by),
            Fact::Elems(of, list) => Fact::Elems(part(of), list),
            Fact::Map(of, key) => Fact::Map(part(of), Aside(part(key.0))),
            Fact::Vec(of) => Fact::Vec(part(of)),
            Fact::Pointer(of) => Fact::Pointer(part(of)),
            Fact::Sum(ok, err, family) => Fact::Sum(part(ok), part(err), family),
            Fact::Tuple(parts, by) => {
                Fact::Tuple(parts.into_iter().map(Fact::settled).collect(), by)
            }
            fact => fact,
        }
    }

    /// Can this fact of a name after a store differ from `before` in an [`Aside`] that counts? A name
    /// that starts as 0 or 1 is a truth value only while each store gives it one.
    pub(super) fn tells_more_than(&self, before: &Fact) -> bool {
        let truth = before.num() == Num::Literal(0, 1);
        is_record(self) || self.by() != By::Itself || is_unit(before) || truth
    }

    /// Is `other` this fact, in each [`Aside`] too?
    pub(super) fn is_exactly(&self, other: &Fact) -> bool {
        match (self, other) {
            (Fact::NotStr(a), Fact::NotStr(b)) => a.0 == b.0,
            (Fact::Str(by), Fact::Str(other)) => by.0 == other.0,
            (Fact::Enum(a, by), Fact::Enum(b, other)) => a == b && by.0 == other.0,
            (Fact::Elems(a, _), Fact::Elems(b, _))
            | (Fact::Map(a, _), Fact::Map(b, _))
            | (Fact::Vec(a), Fact::Vec(b))
            | (Fact::Pointer(a), Fact::Pointer(b)) => a.is_exactly(b),
            (Fact::Sum(a, e, family), Fact::Sum(b, f, other)) => {
                family.0 == other.0 && a.is_exactly(b) && e.is_exactly(f)
            }
            (Fact::Tuple(a, by), Fact::Tuple(b, other)) => {
                by.0 == other.0
                    && a.len() == b.len()
                    && a.iter().zip(b).all(|(a, b)| a.is_exactly(b))
            }
            (a, b) => a == b,
        }
    }
}

impl Decls {
    /// The fact of the value of the operator `node`: a `bool` for a comparison of any operands, else
    /// a number.
    pub(super) fn computed(&self, node: &Node, env: &Env, depth: usize) -> Fact {
        let of = |node: &Node| self.fact_at(node, env, depth).operand();
        let kind = match node {
            Node::Binary {
                op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
                ..
            } => Num::Is("bool"),
            Node::Binary {
                op, left, right, ..
            } => {
                let facts = [left, right].map(|node| of(node));
                // The refused sum of two strings keeps their type, so a store of it is refused too.
                if *op == BinOp::Add && facts.iter().all(|fact| *fact == Fact::STR) {
                    return Fact::STR;
                }
                if let Some(kind) = address_sum(binop_display(op), &facts[0], &facts[1]) {
                    return Fact::number(kind);
                }
                if has_float_arrays(binop_display(op), &facts) {
                    let [left, _] = facts;
                    return left;
                }
                // A refused operator gives no value: `p = p * 8` leaves `p` the record that it is.
                let none = |fact: &Fact| matches!(fact, Fact::Enum(..)) && plain(fact).is_none();
                let none = |fact: &Fact| none(fact) || is_record(fact) || is_text(fact);
                if facts.iter().any(none) {
                    return Fact::Never;
                }
                match facts[0].num().arithmetic(facts[1].num()) {
                    // `true + true` is the number 2.
                    Num::Is("bool") => Num::Is("i64"),
                    kind => kind,
                }
            }
            Node::Neg { operand, .. } | Node::BitNot { operand, .. } => {
                let fact = of(operand);
                if is_text(&fact) {
                    return Fact::Never;
                }
                fact.num().arithmetic(fact.num())
            }
            Node::Bitwise {
                op, left, right, ..
            } => {
                let facts = [left, right].map(|node| of(node));
                if facts.iter().any(is_text) {
                    return Fact::Never;
                }
                let other = usize::from(!matches!(op, BitOp::Shl | BitOp::Shr));
                facts[0].num().arithmetic(facts[other].num())
            }
            _ => Num::Is("bool"),
        };
        let value = matches!(kind, Num::Literal(..)).then(|| crate::opt::fold::const_int(node));
        let value = value.flatten().map(|value| Num::Literal(value, value));
        Fact::number(value.unwrap_or(kind))
    }
}
