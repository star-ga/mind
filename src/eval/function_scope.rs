// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the lowering knows by name in one function: the types of its arguments, of its locals and
//! of its result.
//!
//! [`FunctionScope`] is made new at the head of each body and put back at its end. A constant has
//! one of its own too: its value is lowered where it is read, and its type comes from the constant
//! alone, not from a parameter, a local or a loop variable of a name that it reads.

use super::{FN_RETURNS, MONO, generic_scope};
#[cfg(feature = "std-surface")]
use super::{
    HashMap, NARROW_LOCALS, is_narrow_scalar_ty, is_payload_generic_ty, is_tuple_ann_ty,
    scalar_float_cast_width, scalar_int64_cast_signed,
};
use crate::ast::{Node, Param, TypeAnn};

#[cfg(feature = "std-surface")]
thread_local! {
    /// The declared result of the function that is lowered: a `return` has no type of its own.
    static RESULT: std::cell::RefCell<Option<TypeAnn>> = const { std::cell::RefCell::new(None) };
}

/// The declared result of the function that is lowered.
#[cfg(feature = "std-surface")]
pub(super) fn result() -> Option<TypeAnn> {
    RESULT.with(|result| result.borrow().clone())
}

/// The names of one function. The end of the value gives those of the place around back.
pub(super) struct FunctionScope {
    _arguments: generic_scope::Guard,
    #[cfg(feature = "std-surface")]
    _locals: Locals,
    #[cfg(feature = "std-surface")]
    _result: Result,
}

impl FunctionScope {
    /// The scope of the body of a function that is declared with `params` and `result`.
    pub(super) fn of_body(params: &[Param], body: &[Node], result: Option<TypeAnn>) -> Self {
        #[cfg(not(feature = "std-surface"))]
        let _ = result;
        // Only a module with a generic function reads the types of the arguments.
        let generic = MONO.with(|c| !c.borrow().templates.is_empty());
        let returns = FN_RETURNS.with(|fr| fr.borrow().clone());
        FunctionScope {
            _arguments: generic_scope::enter(generic, params, body, &returns),
            #[cfg(feature = "std-surface")]
            _locals: Locals::of_parameters(params),
            #[cfg(feature = "std-surface")]
            _result: Result(RESULT.with(|own| own.replace(result))),
        }
    }

    /// The scope of the value of a constant.
    pub(super) fn of_constant(value: &Node) -> Self {
        Self::of_body(&[], std::slice::from_ref(value), None)
    }
}

#[cfg(feature = "std-surface")]
struct Result(Option<TypeAnn>);

#[cfg(feature = "std-surface")]
impl Drop for Result {
    fn drop(&mut self) {
        RESULT.with(|result| *result.borrow_mut() = self.0.take());
    }
}

/// The locals with a type that a later assignment, a tuple index or a payload asks for
/// (`NARROW_LOCALS`); it holds those of the place around until its end.
#[cfg(feature = "std-surface")]
pub(super) struct Locals(HashMap<String, TypeAnn>);

#[cfg(feature = "std-surface")]
impl Locals {
    fn of_parameters(params: &[Param]) -> Self {
        let asked = |ty: &TypeAnn| {
            is_narrow_scalar_ty(ty)
                || is_payload_generic_ty(ty)
                || is_tuple_ann_ty(ty)
                || scalar_float_cast_width(ty).is_some()
                || matches!(scalar_int64_cast_signed(ty), Some(false))
        };
        let own = params.iter().filter(|param| asked(&param.ty));
        let own = own.map(|param| (param.name.clone(), param.ty.clone()));
        Locals(NARROW_LOCALS.with(|locals| locals.replace(own.collect())))
    }

    /// The scope of a block, a loop or a region: it sees the names around, and its own end with it.
    pub(super) fn of_block() -> Self {
        Locals(NARROW_LOCALS.with(|locals| locals.borrow().clone()))
    }
}

#[cfg(feature = "std-surface")]
impl Drop for Locals {
    fn drop(&mut self) {
        NARROW_LOCALS.with(|locals| *locals.borrow_mut() = std::mem::take(&mut self.0));
    }
}
