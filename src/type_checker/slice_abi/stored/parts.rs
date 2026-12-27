// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001: the parts of an `Option`, a `Result`, a fixed array, a map or a set fit the parts of
//! the type of its place. The value goes there as a whole, so no part is cut to the narrower
//! type: an `Option<i64>` of 300 in a place of the type `Option<u8>` held a `u8` of 300.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::StructFieldTypes;
use super::addresses::Held;
use super::foreign::Constant;
use super::kinds::{Kind, kind_of};
use super::types::{Ty, integer, is_float};
use super::{Bound, Stores, Want};
use crate::ast::{Node, TypeAnn};
use crate::doc::render_type;
use crate::eval::int_types::generics::HOLE;
use crate::type_checker::TYPE_ERR_CODE;

/// The first two parts of `want` and `found` of which the first does not hold each value of the
/// second. A part of the same width and the other sign, and one that is not known, is none.
fn unfit<'t>(
    want: &'t TypeAnn,
    found: &'t TypeAnn,
    fields: &StructFieldTypes,
) -> Option<(&'t TypeAnn, &'t TypeAnn)> {
    match (want, found) {
        (TypeAnn::Ref { target, .. }, found) => return unfit(target, found, fields),
        (want, TypeAnn::Ref { target, .. }) => return unfit(want, target, fields),
        (
            TypeAnn::Array { element: a, .. } | TypeAnn::Slice { element: a, .. },
            TypeAnn::Array { element: b, .. } | TypeAnn::Slice { element: b, .. },
        ) => return unfit(a, b, fields),
        (
            TypeAnn::Generic { name: a, args },
            TypeAnn::Generic {
                name: b,
                args: others,
            },
        ) if a == b => {
            let mut parts = args.iter().zip(others);
            return parts.find_map(|(a, b)| unfit(a, b, fields));
        }
        _ => {}
    }
    let text = |ty: &TypeAnn| kind_of(ty, fields) == Some(Kind::Text);
    let number = |ty: &TypeAnn| integer(ty).is_some() || is_float(ty);
    let fits = match (integer(want), integer(found)) {
        (Some(a), Some(b)) => a.holds(b) || a.bits == b.bits,
        (None, None) if is_float(want) && is_float(found) => want == found,
        _ if number(want) && number(found) => false,
        _ => !(text(want) && number(found) || number(want) && text(found)),
    };
    (!fits).then_some((want, found))
}

/// Does the source write the parts of `node` here? Then each part was judged at its own place.
fn written_here(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => written_here(inner),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            written_here(left) && written_here(right)
        }
        Node::Call { callee, .. } => matches!(callee.as_str(), "Some" | "Ok" | "Err"),
        Node::ArrayLit { .. }
        | Node::MapLit { .. }
        | Node::SetLit { .. }
        | Node::Tuple { .. }
        | Node::As { .. } => true,
        _ => false,
    }
}

/// `old` with the parts of `new` where it has none.
fn filled(old: &TypeAnn, new: &TypeAnn) -> TypeAnn {
    match (old, new) {
        (TypeAnn::Named(hole), new) if hole == HOLE => new.clone(),
        (
            TypeAnn::Generic { name, args },
            TypeAnn::Generic {
                name: other,
                args: others,
            },
        ) if name == other => {
            let mut parts: Vec<_> = args.iter().zip(others).map(|(a, b)| filled(a, b)).collect();
            parts.extend(others.iter().skip(args.len()).cloned());
            TypeAnn::Generic {
                name: name.clone(),
                args: parts,
            }
        }
        (old, _) => old.clone(),
    }
}

impl Stores<'_> {
    pub(super) fn bind(&mut self, name: &str, ty: Ty, written: bool) {
        self.names.push(Bound {
            name: name.to_string(),
            ty,
            written,
            constant: None,
            held: Held::Number,
        });
    }

    pub(super) fn bound(&self, name: &str) -> Option<&Bound> {
        self.names.iter().rev().find(|bound| bound.name == name)
    }

    /// Refuse `node` of the type `found` where one of its parts does not fit the type of its
    /// place. `true` when this value has its report.
    pub(super) fn part_fault(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        let (Ty::Is(found), false) = (found, written_here(node)) else {
            return false;
        };
        let whole = matches!(
            kind_of(want.ty, self.fields),
            Some(Kind::Sum | Kind::List | Kind::Map | Kind::Set)
        );
        let Some((a, b)) = unfit(want.ty, found, self.fields).filter(|_| whole) else {
            return false;
        };
        let message = format!(
            "{} of type `{}` cannot hold this value of type `{}`: a part of the type `{}` does not \
             fit the type `{}`; take the value apart and write each part with a cast",
            want.place,
            render_type(want.ty),
            render_type(found),
            render_type(b),
            render_type(a)
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    /// What is known of the value of the name that was just bound.
    pub(super) fn fix(&mut self, constant: Option<Constant>, held: Held) {
        let bound = self.names.last_mut().expect("the name just bound");
        (bound.constant, bound.held) = (constant, held);
    }

    /// The name `name` gets `value` of the type `found`: it can carry an address from here on, and
    /// `None`, without a written type, gets the type of what comes later.
    pub(super) fn taken(&mut self, name: &str, value: &Node, found: &Ty) {
        let held = self.held(value);
        let mut names = self.names.iter_mut().rev();
        let Some(bound) = names.find(|bound| bound.name == name) else {
            return;
        };
        if bound.held != Held::Address {
            bound.held = held;
        }
        if let (false, Ty::Is(old), Ty::Is(new)) = (bound.written, &bound.ty, found) {
            bound.ty = Ty::Is(filled(old, new));
        }
    }
}
