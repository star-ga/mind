// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the pass refuses, and why.

use crate::ast::{BinOp, Span};

/// Why a comparison is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusedKind {
    /// A string compared with an operand not known to be a string.
    Mixed,
    /// Two operands, neither of a known type.
    Untyped,
    /// A string literal pattern against a scrutinee not known to be a string.
    Pattern,
    /// A call of a function that another module refuses with this code (see `project`).
    Callee(&'static str),
    /// `s.length` on a string: no record has that member, and no backend lowers the read.
    Member,
    /// `5 as string`, or another literal than the null handle `0`: no string record is there.
    Cast,
    /// A `print` operand of the named aggregate kind, written as its handle.
    PrintAggregate(&'static str),
    /// A `print` operand whose type is not known, so it may be a string.
    PrintUntyped,
    /// This operator on a record, named by `Refused::function`; `true`: no backend builds it yet.
    Operator(&'static str, bool),
    /// [`Self::Operator`] for `==` and `!=` on a value whose address a cast to `i64` gives.
    Same(&'static str, bool),
    /// An order operator or `+` on two strings: it compared or added their addresses.
    Strings(&'static str),
    /// An operator that calculated with the address of a string.
    Text(&'static str),
    /// `==` or `!=` by parts where the type of one side or of a part is not known.
    OperatorUnknown(&'static str),
    /// `==` or `!=` on an enum and another type, which `Refused::function` names.
    Compare(&'static str),
    /// `==` or `!=` on two tuples, `Option` or `Result` values whose types differ.
    Parts(&'static str),
    /// `==` or `!=` on `Option` or `Result` values of which none gives the type of a payload.
    OpenPayload(&'static str),
    /// `==` or `!=` on two results without a value (see `kinds::Num::NoValue`).
    NoValue(&'static str),
    /// A value where another type is expected; `true` for a variant that a cast makes a number.
    Place(bool),
    /// A value that may be read wrongly where a type is declared: a warning; `true` for a text.
    ReadAs(bool),
    /// A value whose type has another name than the declared one (`elements::type_names`).
    Type,
    /// The same where the value may be read rightly: a warning until 0.11 (`LATER_IS_REFUSED`).
    TypeLater,
    /// A value of another enum at a place of an enum, one of them with parts.
    OtherEnum,
    /// A type name that nothing declares; a warning until 0.11 too.
    UnknownType,
    /// An address as a number where it does not surely leave (`certain_address`): a warning.
    AddressLeaves,
    /// A warning with this code, whose text is `what`: the program is built as without it.
    Said(&'static str),
    /// An index that is no number; `true` as for [`Self::Place`].
    Index(bool),
    /// A tuple of the second number of elements, taken apart into the first number of names.
    Names(usize, usize),
    /// A method that changes a constant, which `Refused::what` names.
    Constant,
    /// A cast of a value that is no number, and a cast to an enum.
    CastFrom,
    CastTo,
    /// A prefix `-` or `~` on a written `true` or `false`.
    OnTruth(&'static str),
    /// A form that reads a number as a truth value, or a `bool` or a plain enum as its number: a
    /// warning. It has the right value for each input, and release 0.11 refuses it.
    Soon(Soon),
    /// A method of a list or a map with another number of arguments than it takes.
    Arity,
    /// An index that is a float.
    IndexKind,
    /// A number that is surely no truth value in a place of the type `bool`.
    Truth,
    /// The value of an io call (`println(x)`) that is no text and not known to be an `i64`,
    /// or a number for stderr: no backend writes it (see `io_calls`).
    PrintNumber(&'static str),
}

/// The forms of [`RefusedKind::Soon`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Soon {
    /// A number as a condition or as an operand of `!`, `&&` and `||`.
    Condition,
    /// A `bool` in a place of a number type.
    Number,
    /// A plain enum in a place of a number type.
    Variant,
    /// A number that is not written in a place of the type `bool`: `if b` asks `n != 0`, and `b ==
    /// true` and `b as i64` read the number itself.
    Truth,
    /// A value of another plain enum in a place of an enum, or beside it under this operator.
    OtherEnum(&'static str),
    /// This operator on a `bool` that stands for 1 or 0.
    OnTruth(&'static str),
    /// This operator on a plain enum that stands for its number.
    OnEnum(&'static str),
    /// A prefix `-` on a number of an unsigned type: it wraps.
    Minus,
    /// An index that is a `bool`.
    Index,
    /// An enum value with parts on one way and a number on another one, as a number; at this
    /// operator where it is not empty.
    NumberWay(&'static str),
}

impl RefusedKind {
    /// Whether this refuses a `print` operand. Only a runnable artifact
    /// refuses one (see `print_blockers`): the interpreter prints every value.
    pub(crate) fn is_print(self) -> bool {
        matches!(
            self,
            Self::PrintAggregate(_) | Self::PrintUntyped | Self::PrintNumber(_)
        )
    }
}

/// A comparison that would compare string handles instead of bytes.
pub(crate) struct Refused {
    pub(crate) op: BinOp,
    pub(crate) kind: RefusedKind,
    pub(crate) span: Span,
    /// The function whose body holds the comparison (`None` at module level
    /// and in a closure); for [`RefusedKind::Callee`], the function called.
    pub(crate) function: Option<String>,
    /// What a refusal of `borders` names: the type of the value, or both types.
    pub(crate) what: String,
}
