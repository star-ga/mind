// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the integer pass knows of a name.

use super::variants;
use super::{Origin, Ty};
use crate::ast::{Span, TypeAnn};

/// A name in scope.
#[derive(Clone)]
pub(super) struct Bound {
    pub(super) ty: Ty,
    /// The name holds the 64 bits of a payload (`float_payload`).
    pub(super) payload: bool,
    /// A `let` made the payload of this name a float (`float_payload`); `true`: a fraction is
    /// written for it.
    pub(super) converted: Option<bool>,
    /// The engine records the type under the name.
    pub(super) seen: bool,
    /// A 32-bit value of the back end (`Typer::is_half`).
    pub(super) half: bool,
    /// The back end may hold the value in 32 bits (`Typer::may_be_half`).
    pub(super) may_be_half: bool,
    /// The build may hold the value as a constant (`wide_constants`).
    pub(super) constant: bool,
    /// The back end holds a float of this name at the width of its type (`Typer::single`).
    pub(super) single: bool,
    /// Its float is calculated of the whole numbers of a list that grows (`floats::held`).
    pub(super) held: bool,
    /// The `let` with an untyped literal: an assignment may still give the type.
    pub(super) open: Option<Span>,
    /// The binding without a written type: a later use may still give it (`variants`).
    pub(super) from: Option<variants::Binding>,
    /// The value is an `Option` and `ty` does not say so (`none_arm`).
    pub(super) option: Option<Ty>,
    /// The type of a sum whose payloads a later value may still type (`none_arm`).
    pub(super) later: Option<Ty>,
    /// A counter of a range, a later payload, or a value made of one: no program wrote its type.
    pub(super) unwritten: Option<Origin>,
    /// It is a `let mut`.
    pub(super) changes: bool,
    /// The length of an array of literals (`two_arrays`).
    pub(super) table: Option<usize>,
    /// A loop over the elements of two arrays gave the value (`two_arrays`).
    pub(super) looped: bool,
    /// The length of the literal of numbers that the name stands for: no list (`fixed_copy`).
    pub(super) literal: Option<usize>,
    /// A branch or a block gave such a name its value: the build knows no length of it (`kept_array`).
    pub(super) given: bool,
    /// The written type of a name that holds its own list for a fixed array (`places::fixed_copy`).
    pub(super) fixed: Option<TypeAnn>,
    /// The `let` of a new or unsigned `Vec` without a written element (`vec_element`).
    pub(super) vec: Option<Span>,
}

impl Bound {
    /// A value that goes into the name is copied there (`places::fixed_copy`).
    pub(super) fn is_fixed(&self) -> bool {
        self.fixed.is_some() || matches!(self.ty, Ty::Is(TypeAnn::Array { .. }))
    }

    /// A name of the type `ty` of which nothing else is known.
    pub(super) fn new(ty: Ty, seen: bool) -> Self {
        Bound {
            ty,
            seen,
            half: false,
            may_be_half: false,
            constant: false,
            single: false,
            held: false,
            open: None,
            from: None,
            option: None,
            later: None,
            unwritten: None,
            changes: false,
            vec: None,
            literal: None,
            given: false,
            fixed: None,
            table: None,
            looped: false,
            payload: false,
            converted: None,
        }
    }
}
