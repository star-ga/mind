// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a number in a fact, and the one of a calculation with it.

/// The type of a number, a `bool` or unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) enum Num {
    /// The pass did not establish it.
    Open,
    /// An integer literal between these two values: it takes the type of its place.
    Literal(i64, i64),
    /// A float literal.
    Float,
    /// One of `SCALAR_NAMES`.
    Is(&'static str),
    /// The result of `&`, `|` or `^` of this type of 8 or 16 bits: a number of the type that asks for
    /// no width until release 0.11 (`int_types`, `bits_type`). `Fact::num` gives the type.
    Bits(&'static str),
    /// The address of a struct or of a part of one, in an integer of 64 bits.
    Address,
    /// No value; `true` for the one of a statement, which the build does not give as a unit.
    NoValue(bool),
}

impl Num {
    /// An integer without a declared type whose value is not known.
    pub(in super::super) const WIDE: Num = Num::Literal(i64::MIN, i64::MAX);

    /// The type, also of a number that asks for no width.
    pub(super) fn typed(self) -> Num {
        match self {
            Num::Bits(name) => Num::Is(name),
            kind => kind,
        }
    }

    /// The result of `&`, `|` or `^` whose operands give `self`.
    pub(super) fn of_bits(self) -> Num {
        match self.typed() {
            Num::Is(name @ ("i8" | "i16" | "u8" | "u16")) => Num::Bits(name),
            kind => kind,
        }
    }

    pub(in super::super) fn is_float(self) -> bool {
        matches!(self, Num::Float | Num::Is("f32" | "f64"))
    }

    /// Has a number of this type the 64 bits of an address?
    pub(in super::super) fn is_wide(self) -> bool {
        matches!(
            self,
            Num::Open | Num::Address | Num::Is("i64" | "u64" | "usize" | "isize")
        )
    }

    /// The largest number that a place of this type holds, where the places of an enum can pass it.
    pub(in super::super) fn most(self) -> i64 {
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
    pub(in super::super) fn holds(self, low: i64, high: i64) -> bool {
        let (least, most) = match self {
            Num::Is("u64") => (0, i64::MAX),
            Num::Is("i64" | "usize" | "isize") => (i64::MIN, i64::MAX),
            _ => match self.small_range() {
                Some(range) => range,
                None => return false,
            },
        };
        least <= low && high <= most
    }

    /// The least and the largest number of an integer type of 8, 16 or 32 bits.
    pub(in super::super) fn small_range(self) -> Option<(i64, i64)> {
        Some(match self {
            Num::Is("i8") => (i8::MIN.into(), i8::MAX.into()),
            Num::Is("i16") => (i16::MIN.into(), i16::MAX.into()),
            Num::Is("i32") => (i32::MIN.into(), i32::MAX.into()),
            Num::Is("u8") => (0, u8::MAX.into()),
            Num::Is("u16") => (0, u16::MAX.into()),
            Num::Is("u32") => (0, u32::MAX.into()),
            _ => return None,
        })
    }

    /// The type of the arithmetic result of `self` and `other`.
    pub(in super::super) fn arithmetic(self, other: Num) -> Num {
        match self.join(other) {
            Num::Literal(..) => Num::WIDE,
            kind => kind,
        }
    }

    /// The type of a value that has the type `self` or `other`; a literal takes the other one.
    pub(in super::super) fn join(self, other: Num) -> Num {
        match (self, other) {
            (a, b) if a == b => a,
            (Num::Bits(name), Num::Literal(low, high))
            | (Num::Literal(low, high), Num::Bits(name))
                if Num::Is(name).holds(low, high) =>
            {
                Num::Bits(name)
            }
            (Num::Bits(_), _) | (_, Num::Bits(_)) => self.typed().join(other.typed()),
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
