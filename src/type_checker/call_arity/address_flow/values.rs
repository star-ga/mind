// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The values that the walk of the parent module follows, and how two of them go together: on
//! two ways, in a sum and in a product. A value that is made from an address stays one through
//! arithmetic; only the places where the program gives a number out look at it (see `leaves`).

use super::facts;
use crate::ast::Span;

/// What a message names a number that is made from an address.
pub(super) const SUM: &str = "a number combined with the address of a text or a record";
/// The same for `0 - s`: with another address it gives a number again.
pub(super) const NEG: &str = "a number taken from a text";

/// A value that is an address.
#[derive(Clone, PartialEq)]
pub(super) struct Handle<'a> {
    pub(super) span: Span,
    pub(super) what: &'static str,
    /// The struct of the module that the value is.
    pub(super) of: Option<&'a str>,
    /// The parameter that the value is.
    pub(super) bit: u64,
    pub(super) fields: Option<Vec<(&'a str, Val<'a>)>>,
}

impl Handle<'_> {
    pub(super) fn new(what: &'static str) -> Self {
        Handle {
            span: Span::new(0, 0),
            what,
            of: None,
            bit: 0,
            fields: None,
        }
    }

    /// Another value of the same type.
    pub(super) fn bare(&self) -> Self {
        Handle {
            bit: 0,
            fields: None,
            ..*self
        }
    }
}

#[derive(Clone, PartialEq)]
pub(super) enum Val<'a> {
    Other,
    /// An integer literal that is not 0.
    Literal(Span),
    /// A number that the source writes: 0, or a literal that a place of a number holds.
    Plain,
    Handle(Handle<'a>),
    /// The address of the value at the span, on a place of a number.
    Address(Span, &'static str),
    /// An address on one way and a number on another one.
    Maybe(Span),
    /// These parameters of a number type, or such a parameter and a number.
    Params(u64),
    /// Made by arithmetic from these parameters; `false`: on one way only.
    Made(u64, bool),
    /// The integer literal at the span, on a place of the named type.
    Wrong(Span, &'static str),
    /// A number made of a text; with the place of the text when `+` made it (see `sums`).
    Summed(Option<Span>),
}

impl Val<'_> {
    /// Where the text stands, when this value is an address on each way.
    pub(super) fn surely(&self) -> Option<Span> {
        match self {
            Val::Address(at, _) | Val::Summed(Some(at)) => Some(*at),
            _ => None,
        }
    }

    fn maybe(&self) -> Option<Span> {
        match self {
            Val::Maybe(at) => Some(*at),
            _ => None,
        }
    }

    /// The parameters that this value is made of, and whether it is on each way.
    fn of_params(&self) -> Option<(u64, bool)> {
        match self {
            Val::Params(bits) => Some((*bits, true)),
            Val::Made(bits, sure) => Some((*bits, *sure)),
            _ => None,
        }
    }

    /// The value that comes from one of two ways.
    pub(super) fn merge(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        match (self.surely(), other.surely()) {
            (Some(_), Some(_)) => {
                return match (self, other) {
                    (a @ Val::Address(_, SUM), _) | (_, a @ Val::Address(_, SUM)) => a,
                    (a @ Val::Summed(_), _) | (_, a @ Val::Summed(_)) => a,
                    (a, _) => a,
                };
            }
            (Some(at), None) | (None, Some(at)) => return Val::Maybe(at),
            (None, None) => {}
        }
        match (self, other) {
            (a @ Val::Maybe(_), _) | (_, a @ Val::Maybe(_)) => a,
            (a @ Val::Summed(None), _) | (_, a @ Val::Summed(None)) => a,
            (Val::Handle(a), Val::Handle(b)) => Val::Handle(Handle {
                of: a.of.filter(|_| a.of == b.of),
                ..a.bare()
            }),
            (Val::Made(a, s), Val::Made(b, t)) => Val::Made(a | b, s && t),
            (Val::Made(a, s), Val::Params(b)) | (Val::Params(b), Val::Made(a, s)) => {
                Val::Made(a | b, s)
            }
            (Val::Made(a, _), _) | (_, Val::Made(a, _)) => Val::Made(a, false),
            _ => Val::Other,
        }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        match (self, other) {
            // `p + (0 - s)` is the difference of two addresses.
            (Val::Address(_, NEG), Val::Address(_, what))
            | (Val::Address(_, what), Val::Address(_, NEG))
                if what != NEG =>
            {
                Val::Other
            }
            (a @ Val::Address(..), _) | (_, a @ Val::Address(..)) => a,
            (a @ Val::Summed(Some(_)), _) | (_, a @ Val::Summed(Some(_))) => a,
            (a @ Val::Maybe(_), _) | (_, a @ Val::Maybe(_)) => a,
            (a @ Val::Summed(None), _) | (_, a @ Val::Summed(None)) => a,
            (Val::Params(a), Val::Params(b)) => Val::Params(a | b),
            (Val::Made(a, s), Val::Made(b, t)) => Val::Made(a | b, s || t),
            (Val::Made(a, s), Val::Params(b)) | (Val::Params(b), Val::Made(a, s)) => {
                Val::Made(a | b, s)
            }
            (a @ Val::Made(..), _) | (_, a @ Val::Made(..)) => a,
            (a @ Val::Params(_), _) | (_, a @ Val::Params(_)) => a,
            _ => Val::Other,
        }
    }

    /// `*`, `/` and `%`: the result is made from what the operands are made from.
    pub(super) fn product(&self, other: &Self) -> Self {
        if let Some(at) = self.surely().or_else(|| other.surely()) {
            return Val::Address(at, SUM);
        }
        if let Some(at) = self.maybe().or_else(|| other.maybe()) {
            return Val::Maybe(at);
        }
        match (self.of_params(), other.of_params()) {
            (Some((a, s)), Some((b, t))) => Val::Made(a | b, s || t),
            (Some((a, s)), None) | (None, Some((a, s))) => Val::Made(a, s),
            (None, None) => Val::Other,
        }
    }

    /// The same value where it is not sure that it differs from run to run.
    pub(super) fn doubtful(self) -> Self {
        match (self.surely(), self) {
            (Some(at), _) => Val::Maybe(at),
            (None, Val::Params(bits) | Val::Made(bits, _)) => Val::Made(bits, false),
            (None, val) => val,
        }
    }

    pub(super) fn negated(self) -> Self {
        match self {
            Val::Address(at, NEG) => Val::Address(at, SUM),
            Val::Address(at, _) => Val::Address(at, NEG),
            val => val.plus(Val::Other),
        }
    }

    /// The result of a callee that computed it from this argument, on each way when `sure`.
    pub(super) fn through(self, sure: bool) -> Self {
        match self.surely() {
            Some(at) if sure => return Val::Address(at, SUM),
            Some(at) => return Val::Maybe(at),
            None => {}
        }
        match self {
            val @ Val::Maybe(_) => val,
            Val::Params(bits) => Val::Made(bits, sure),
            Val::Made(bits, made) => Val::Made(bits, made && sure),
            _ => Val::Other,
        }
    }

    pub(super) fn without_fields(mut self) -> Self {
        if let Val::Handle(handle) = &mut self {
            handle.fields = None;
        }
        self
    }

    /// The check of a `let` and of an assignment refuses a number for a record itself.
    pub(super) fn unless_record_literal(self) -> Self {
        match self {
            Val::Wrong(_, facts::RECORD) => Val::Other,
            val => val,
        }
    }

    /// Where the text stands, when this value is one.
    pub(super) fn text_at(&self) -> Option<Span> {
        match self {
            Val::Handle(handle) if handle.what == facts::TEXT => Some(handle.span),
            _ => None,
        }
    }

    /// Where the text or the record stands, when this value is one: `+` and `-` take its address.
    pub(super) fn record_at(&self) -> Option<Span> {
        match self {
            Val::Handle(handle) if matches!(handle.what, facts::TEXT | facts::RECORD) => {
                Some(handle.span)
            }
            _ => None,
        }
    }

    pub(super) fn may_be_number(&self) -> bool {
        matches!(
            self,
            Val::Other
                | Val::Literal(_)
                | Val::Plain
                | Val::Params(_)
                | Val::Made(..)
                | Val::Maybe(_)
                | Val::Summed(_)
        )
    }

    /// The value cast to a number type.
    pub(super) fn cast(self) -> Self {
        match self.text_at() {
            Some(_) => Val::Summed(None),
            None => self.plus(Val::Other),
        }
    }

    /// The value that a store keeps: a sum with a text is an address from here on.
    pub(super) fn kept(self) -> Self {
        match self {
            Val::Summed(Some(at)) => Val::Address(at, SUM),
            val => val,
        }
    }
}
