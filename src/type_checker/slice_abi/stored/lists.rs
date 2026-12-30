// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a place of a list type takes.
//!
//! A list travels as a handle. A number there was followed as an address. A list of another
//! element was read and written at the width of the place, so its owner held values that its type
//! cannot hold.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::{COLLECTION_OWNER_ASSIGN_CODE, SLICE_ARG_ABI_CODE, SLICE_CAPABILITY_CODE};
use super::foreign::Constant;
use super::shared::{self, Report};
use super::static_call::{STATIC_ARGUMENT, VARIANT_FIELD};
use super::types::{self, Ty, integer, is_float, is_list, is_raw};
use super::{ELEMENT, Stores, Want};
use crate::ast::{Literal, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{NARROWING_CODE, SIGN_CHANGE_CODE, Span as Place};
use crate::doc::render_type;
use crate::type_checker::TYPE_ERR_CODE;

const MIXED: &str = "the list holds `i64`: the `u64` element keeps its bits and compares as a \
                     negative number above 9223372036854775807; write `let v: array<u64> = [..]` \
                     or a cast";

/// Whether the elements of a list have a `u64` and a signed type. A literal takes the type of
/// the others; where the type of another element is not known, the answer is no.
fn mixes_signs(elements: &[Ty]) -> bool {
    let (mut unsigned, mut signed) = (false, false);
    for element in elements {
        match element {
            Ty::Int => {}
            Ty::Is(ty) | Ty::Free(ty) => match integer(ty) {
                Some(found) if found.signed => signed = true,
                Some(found) => unsigned |= found.bits == 64,
                None => return false,
            },
            _ => return false,
        }
    }
    unsigned && signed
}

/// The element type of `array<T>` or `Vec<T>`, the lists that grow, also behind a borrow.
fn listed(ty: &TypeAnn) -> Option<&TypeAnn> {
    match ty {
        TypeAnn::Generic { name, args } if matches!(name.as_str(), "array" | "Vec") => args.first(),
        TypeAnn::Ref { target, .. } => listed(target),
        _ => None,
    }
}

pub(super) fn unparen(mut node: &Node) -> &Node {
    while let Node::Paren(inner, _) = node {
        node = inner;
    }
    node
}

/// How the elements of two lists differ.
#[derive(PartialEq)]
enum Elements {
    Same,
    Sign,
    Other,
}

/// Whether the element type `to` holds each value of the narrower element type `from`.
fn widens(to: &TypeAnn, from: &TypeAnn) -> bool {
    let both = integer(to).zip(integer(from));
    both.is_some_and(|(to, from)| to.bits > from.bits && to.holds(from))
}

/// Compare the element types of two lists. Only numbers are judged: a type that is not known, a
/// type parameter or a record is admitted.
fn compare(want: &TypeAnn, found: &TypeAnn) -> Elements {
    if let (Some(want), Some(found)) = (listed(want), listed(found)) {
        return compare(want, found);
    }
    match (integer(want), integer(found)) {
        (Some(a), Some(b)) if a.bits != b.bits => Elements::Other,
        (Some(a), Some(b)) if a.signed != b.signed => Elements::Sign,
        (Some(_), None) if is_float(found) => Elements::Other,
        (None, Some(_)) if is_float(want) => Elements::Other,
        (None, None) if is_float(want) && is_float(found) && want != found => Elements::Other,
        _ => Elements::Same,
    }
}

impl Stores<'_> {
    /// An array literal: each element goes to the element type of the written type of its place.
    pub(super) fn array_lit(&mut self, node: &Node, elements: &[Node], want: Option<Want>) -> Ty {
        let ty = want.and_then(|want| super::types::element_of(want.ty));
        let inner = ty.as_ref().map(|ty| Want { ty, place: ELEMENT });
        let mut types = Vec::with_capacity(elements.len());
        for element in elements {
            let ty = self.node(element, inner);
            if inner.is_none() {
                // An element keeps its 64 bits: the text of a constant is not beside it.
                let direct = !self.names_number(element);
                self.wide_untyped(element, &ty, "an array element", direct);
            }
            types.push(ty);
        }
        if want.is_none() && mixes_signs(&types) {
            self.mixed = Some(node.span());
        }
        let all = types.into_iter().reduce(Ty::merge);
        let found = Ty::list(all);
        self.fit(node, found, want)
    }

    /// The value of a `let` without a written type: a list with both signs holds `i64`.
    pub(super) fn mixed_list(&mut self, value: &Node) {
        let mut value = value;
        while let Node::Paren(inner, _) = value {
            value = inner;
        }
        if self.mixed == Some(value.span()) {
            self.report(MIXED.to_string(), value.span(), SIGN_CHANGE_CODE);
        }
    }

    /// Refuse `node` of the type `found` in a place of a list, a map or a set. `true` when this
    /// value has its report.
    pub(super) fn list_fault(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        if !is_list(want.ty) {
            return false;
        }
        let (place, to) = (want.place, render_type(want.ty));
        // A value that the source fixes counts by its value, however it is written. A row of
        // a list of lists is read as a list at once, so no mark stands there.
        let mark = self.constant(node, 0).is_some_and(Constant::marks_no_list);
        if !(mark && want.place != "an array element") && self.number(node, found) {
            let message = format!(
                "{place} of type `{to}` cannot hold a number: a list, a map or a set stands \
                 there; `[x]` is a list of one number"
            );
            self.report_list(message, node.span());
            return true;
        }
        // A value that only the run knows can be the handle of a list, or any number.
        let whole = matches!(found, Ty::Is(ty) | Ty::Free(ty) if integer(ty).is_some());
        // A result is how std hands out the list that it built in raw memory.
        let computed = whole && want.place != "the result" && !is_raw(node);
        if computed && self.constant(node, 0).is_none() {
            let message = format!(
                "{place} of type `{to}` takes this integer: only the handle of a list, a map \
                 or a set, 0 for none or -1 for a cleared one belongs there"
            );
            self.report(message, node.span(), NARROWING_CODE);
        }
        match unparen(node) {
            // A literal is judged element by element; a cast says which element is wanted.
            Node::ArrayLit { .. } | Node::As { .. } => false,
            _ => self.other_elements(node, found, want),
        }
    }

    fn other_elements(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        let Ty::Is(ty) = found else {
            return false;
        };
        let (Some(to), Some(from)) = (listed(want.ty), listed(ty)) else {
            return false;
        };
        let (place, full, given) = (want.place, render_type(want.ty), render_type(ty));
        match compare(to, from) {
            Elements::Same => false,
            Elements::Sign => {
                let message = format!(
                    "{place} of type `{full}` takes this value of type `{given}`: the sign of the \
                     element changes; copy the elements into a new `{full}`, a later release \
                     refuses it"
                );
                self.report(message, node.span(), SIGN_CHANGE_CODE);
                false
            }
            Elements::Other => {
                let message = format!(
                    "{place} of type `{full}` cannot hold this value of type `{given}`: a list \
                     is shared, so its element type cannot change; copy the elements into a new \
                     `{full}`"
                );
                self.report_list(message.clone(), node.span());
                let place = matches!(
                    want.place,
                    "an argument"
                        | "a variable"
                        | "the result"
                        | "a field"
                        | "an array element"
                        | STATIC_ARGUMENT
                        | VARIANT_FIELD
                );
                if place && widens(to, from) {
                    shared::note(Report::Wider, node.span(), &message);
                }
                true
            }
        }
    }

    /// Whether `node` is a number and no handle: a value that the source fixes, a float or a
    /// `bool`. A computed `i64` can carry the handle of a list, so it is admitted.
    fn number(&self, node: &Node, found: &Ty) -> bool {
        let fixed = self.constant(node, 0);
        match found {
            Ty::Int | Ty::High | Ty::Float => true,
            Ty::Is(ty) | Ty::Free(ty) => {
                is_float(ty)
                    || *ty == TypeAnn::ScalarBool
                    || integer(ty).is_some() && fixed.is_some()
            }
            Ty::Unknown | Ty::Never => false,
        }
    }

    /// Report a fault of a list, unless the boundary rule of lists has refused this line.
    fn report_list(&mut self, message: String, span: Span) {
        if !self.boundary_refused(span) {
            self.report(message, span, TYPE_ERR_CODE);
        }
    }

    fn boundary_refused(&self, span: Span) -> bool {
        let line = Place::from_offsets(self.src, span.start(), span.end(), self.file).line;
        let codes = [
            SLICE_ARG_ABI_CODE,
            SLICE_CAPABILITY_CODE,
            COLLECTION_OWNER_ASSIGN_CODE,
        ];
        self.errs.iter().any(|old| {
            codes.contains(&old.code) && old.span.as_ref().is_some_and(|at| at.line == line)
        })
    }

    /// The type of the element that `receiver[index]` reads.
    pub(super) fn read_element(&mut self, receiver: &Node, index: &Node) -> Ty {
        self.node(index, None);
        let of = self.node(receiver, None);
        self.literal_key(&of, index);
        of.element()
    }

    /// `let x = match ..` or `let x = if ..` where one arm gives a list and another a number:
    /// the number was followed as an address. A written type judges the arms itself.
    pub(super) fn mixed_arms(&mut self, value: &Node) {
        let arms: Vec<(Option<&Pattern>, &Node)> = match unparen(value) {
            Node::Match { arms, .. } => arms
                .iter()
                .map(|arm| (Some(&arm.pattern), &arm.body))
                .collect(),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => [then_branch, other]
                .into_iter()
                .filter_map(|branch| branch.last())
                .map(|last| (None, last))
                .collect(),
            _ => return,
        };
        let (mut list, mut number) = (false, false);
        for (pattern, mut leaf) in arms {
            while let Node::Block { stmts, .. } = unparen(leaf) {
                match &stmts[..] {
                    [only] => leaf = only,
                    _ => break,
                }
            }
            match unparen(leaf) {
                Node::ArrayLit { .. } => list = true,
                Node::Lit(Literal::Int(_) | Literal::Float(_), _) => number = true,
                Node::Lit(Literal::Ident(name), _) if !binds(pattern, name) => {
                    list |= matches!(
                        self.bound(name).map(|bound| &bound.ty),
                        Some(Ty::Is(ty) | Ty::Free(ty))
                            if is_list(ty)
                                || matches!(ty, TypeAnn::Slice { .. } | TypeAnn::Array { .. })
                    );
                }
                _ => {}
            }
        }
        if list && number {
            let message = "one arm of this value gives a list and another one a number: each arm \
                           has to give a list"
                .to_string();
            shared::note(Report::Mixed, value.span(), &message);
            self.report_list(message, value.span());
        }
    }
}

/// Whether `pattern` gives the name `name` a new value.
fn binds(pattern: Option<&Pattern>, name: &str) -> bool {
    let mut bound = false;
    if let Some(pattern) = pattern {
        types::pattern(pattern, Ty::Unknown, &mut |leaf, _| {
            bound |= matches!(leaf, Pattern::Ident(other) if other == name);
        });
    }
    bound
}
