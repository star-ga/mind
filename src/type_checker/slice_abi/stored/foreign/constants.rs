// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A module constant in a place with a written integer type is judged by its value.
//!
//! `lib.K` is the constant of `lib`. A bare name is the one of this file or the ones of its
//! imports, which have to agree. A value that cannot be told is judged by its type, as before.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

#[cfg(feature = "cross-module-imports")]
use super::super::super::aliases::const_record;
use super::super::Stores;
use super::super::types::integer;
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::doc::render_type;
use crate::type_checker::TYPE_ERR_CODE;

/// The constant that `name` at `span` names with its module: `None` for a name written without
/// one, `Some(None)` when that constant cannot be read.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
pub(super) fn of_module(name: &str, span: Span) -> Option<Option<(Vec<TypeAnn>, Node)>> {
    use crate::project::active_module_table::owned_consts::written_owner;
    written_owner(span, name)?;
    Some(meant(name, span).pop().flatten())
}

#[cfg(not(all(feature = "cross-module-imports", feature = "std-surface")))]
pub(super) fn of_module(_name: &str, _span: Span) -> Option<Option<(Vec<TypeAnn>, Node)>> {
    None
}

/// The constants that are read for one value at most.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
const STEPS: u32 = 256;

impl Stores<'_> {
    /// Whether the integer type `want` holds the value of the module constant that `node`
    /// names: such a name is judged by its value, as a literal is. `None` for a constant whose
    /// value cannot be told, and for a name that a `let` or a parameter holds.
    pub(in super::super) fn constant_judged(&self, node: &Node, want: &TypeAnn) -> Option<bool> {
        match node {
            Node::Paren(inner, _) => self.constant_judged(inner, want),
            Node::Lit(Literal::Ident(name), span)
                if self.bound(name).is_none() || of_module(name, *span).is_some() =>
            {
                let (int, value) = (integer(want)?, module_value(name, *span)?);
                let top = 1i128 << (int.bits - u32::from(int.signed));
                let low = if int.signed { -top } else { 0 };
                Some((low..top).contains(&value))
            }
            _ => None,
        }
    }

    pub(in super::super) fn constant_fits(&self, node: &Node, want: &TypeAnn) -> bool {
        self.constant_judged(node, want) == Some(true)
    }

    /// A part of a list, a map or a set takes no constant that its type does not hold, as each
    /// other place of that type. Some stores give their value no written type to fit.
    pub(in super::super) fn refuse_unfit_part(&mut self, value: &Node, part: &TypeAnn) {
        // A part of 64 bits keeps every bit: its type rule warns for the sign where it has one.
        let narrow = integer(part).is_some_and(|int| int.bits < 64);
        if !narrow || self.constant_judged(value, part) != Some(false) {
            return;
        }
        let ty = render_type(part);
        let message = format!(
            "a part of type `{ty}` cannot hold this value of a constant: write the cast `as {ty}`"
        );
        self.report(message, value.span(), TYPE_ERR_CODE);
    }
}

/// The written types and the value of each constant that `name` at `span` can mean; `None` for
/// one that cannot be read.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
fn meant(name: &str, span: Span) -> Vec<Option<(Vec<TypeAnn>, Node)>> {
    use super::super::super::aliases::canonical_in_owner;
    use crate::ir::project_consts::project_const_value;
    use crate::project::active_module_table::owned_consts;
    let complete = |key: &str| {
        let (owner, name) = key.rsplit_once('.')?;
        let declared = crate::qualified_enums::imported_const_declared_types(name)
            .into_iter()
            .filter(|(module, _)| module == owner)
            .map(|(module, ty)| canonical_in_owner(&ty, &module))
            .collect();
        Some((declared, project_const_value(key)?))
    };
    // A value of a constant of another module names its constants completely.
    if name.contains('.') {
        return vec![complete(name)];
    }
    match owned_consts::written_owner(span, name) {
        Some(owner) => vec![owner.and_then(|owner| complete(&owned_consts::key(&owner, name)))],
        None => {
            // The one of this file and the ones of its imports: they have to agree.
            let mut found = vec![const_record(name, 0)];
            found.extend(
                owned_consts::declared_by(name)
                    .iter()
                    .map(|key| complete(key)),
            );
            found
        }
    }
}

/// The number that `name` at `span` holds, when each constant that it can mean gives that one.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
fn named(name: &str, span: Span, left: &mut u32) -> Option<(i64, Option<TypeAnn>)> {
    use crate::project::active_module_table::owned_consts::number;
    *left = left.checked_sub(1)?;
    let mut found: Option<(i64, Option<TypeAnn>)> = None;
    for constant in meant(name, span) {
        let (declared, value) = constant?;
        let mut held = number::of(&value, &mut |read, span| named(read, span, left))?;
        for ty in &declared {
            held = match ty {
                // The word of a `usize` or an `isize` is the 64 bits.
                TypeAnn::Named(word) if word == "usize" || word == "isize" => {
                    (held.0, Some(ty.clone()))
                }
                _ => number::typed(held.0, ty)?,
            };
        }
        if found.as_ref().is_some_and(|other| other.0 != held.0) {
            return None;
        }
        found = Some(held);
    }
    found
}

/// The value of the module constant `name`, as its type reads it.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
fn module_value(name: &str, span: Span) -> Option<i128> {
    let mut left = STEPS;
    let (number, ty) = named(name, span, &mut left)?;
    let unsigned = ty
        .as_ref()
        .and_then(integer)
        .is_some_and(|int| !int.signed && int.bits == 64);
    Some(if unsigned {
        i128::from(number as u64)
    } else {
        i128::from(number)
    })
}

#[cfg(not(all(feature = "cross-module-imports", feature = "std-surface")))]
fn module_value(_name: &str, _span: Span) -> Option<i128> {
    None
}
