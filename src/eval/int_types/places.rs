// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value that goes into a place with a written type is cut to that type.
//!
//! An engine cuts the value of a variable, an argument or a result itself. It reads a part of a
//! literal (an element, a tuple part, a payload, a map value) and a constant as they are written,
//! so this pass writes the cast there.

use super::floats::is_f32;
use super::key_texts::key_of;
use super::ty::{
    Int, OPEN, Ty, element, generic, int_of, is_float, loses_sign, merge, parts_of_ref, round,
    scalar,
};
use super::variants::{self, Binding};
use super::{Engine, Typer, above_i64};
use crate::ast::{Node, StructLitField, TypeAnn};
use crate::eval::declared_width::NarrowScalar;
use crate::eval::one_tuple;

mod fixed_copy;
mod hidden_names;
mod second_name;
mod stored_parts;
pub(crate) mod truths;

impl Typer<'_> {
    /// `value`, of the type `ty`, goes into a place of the type `place`. A signed place reads its
    /// low bits with their sign, and an engine that still has the value for a `u64` cuts it
    /// without one: the cast tells it.
    pub(super) fn store(&mut self, value: &mut Node, ty: &Ty, place: &TypeAnn) {
        self.unheld_placed(value, place);
        let signed = matches!(
            int_of(place),
            Some(
                Int::Wide
                    | Int::Narrow(NarrowScalar::Signed(_))
                    | Int::Half(NarrowScalar::Signed(_))
            )
        );
        if signed && ty.int() == Some(Int::U64) {
            self.cast(value, place);
        }
        // A number that the back end holds in 32 bits has 64 of them in a place of 64 bits, and
        // widens by its own sign before the cut to a place of the other sign.
        let unsigned = matches!(int_of(place), Some(Int::Half(NarrowScalar::Unsigned(_))));
        let widens = match (ty.int(), int_of(place)) {
            (Some(Int::Half(_)), Some(Int::Wide | Int::U64)) => true,
            (Some(Int::Half(NarrowScalar::Signed(_))), _) => unsigned,
            (Some(Int::Half(NarrowScalar::Unsigned(_))), _) => signed,
            _ => false,
        };
        if widens && self.may_be_half(value) {
            self.cast(value, &TypeAnn::ScalarI64);
        }
    }

    /// [`Self::store`] for the result of the function: one of 32 bits is cut at the return.
    pub(super) fn store_result(&mut self, value: &mut Node, ty: &Ty) {
        let Some(place) = self.result.clone() else {
            return;
        };
        if matches!(int_of(&place), Some(Int::Narrow(_))) {
            self.store(value, ty, &place);
        }
        self.truth_result(value, ty, &place);
        self.fill_place(value, ty, &place);
    }

    pub(super) fn constant(&mut self, value: &mut Node, place: &TypeAnn) -> Ty {
        let ty = self.expr(value);
        let place = self.decls.resolve(place);
        // A scalar constant is cut where it is read; the parts of a constant list are not.
        if ty == Ty::Lit && int_of(&place).is_some() {
            self.settle(value, &place);
        } else {
            self.part(value, &place);
        }
        Ty::No
    }

    pub(super) fn struct_lit(&mut self, name: &str, fields: &mut [StructLitField]) -> Ty {
        let owner = Ty::Is(self.decls.resolve(&TypeAnn::Named(name.to_string())));
        for field in fields {
            let want = self.wanted_field(&owner, &field.name);
            if self.may_hold(&field.value) {
                let place = match self.field(&owner, &field.name) {
                    Ty::No => self.payload_of(name, |name, _| name == Some(field.name.as_str())),
                    place => place,
                };
                self.whole_typed(&field.value, Some(&place.ann()));
            }
            let ty = self.at(&mut field.value, want.as_ref());
            if name.starts_with("__clenv_") && !self.numbers(&ty).is_empty() {
                let at = (name.to_string(), field.name.clone());
                self.captured.insert(at, ty);
            }
            let (place, payload) = match self.field(&owner, &field.name) {
                Ty::No => {
                    let part = self.payload_of(name, |name, _| name == Some(field.name.as_str()));
                    (part, true)
                }
                place => (place, false),
            };
            if let Ty::Is(place) = place {
                self.fill(&mut field.value, &place);
                // A named part of a variant holds its type, as a part in parentheses does.
                if payload {
                    self.part(&mut field.value, &place);
                }
            }
        }
        match self.variant_of(name) {
            Ty::No => owner,
            variant => variant,
        }
    }

    /// A store in an element or in a field.
    pub(super) fn set(&mut self, node: &mut Node) -> Ty {
        match node {
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                let made = self.made(receiver);
                self.lend(receiver);
                let list = self.expr(receiver);
                // A part of a fixed array of floats is a float place, one of a list that
                // grows is not: no build stores a float in it.
                let fixed = matches!(list, Ty::Is(TypeAnn::Array { .. }));
                let of = element(list.clone());
                self.whole_count(index);
                self.expr(index);
                self.whole_part(value, &list);
                let ty = self.at(value, variants::written(&of));
                self.unheld_element(value, &ty, &list, made);
                if let Ty::Is(place) = of {
                    if fixed {
                        self.float_place(value, &place);
                        self.rounded(value, &ty, &place);
                    }
                    self.part(value, &place);
                    self.new_list(&Ty::Is(place), value);
                }
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                self.lend(receiver);
                let owner = self.expr(receiver);
                let of = self.field(&owner, field);
                if of.int().is_some() {
                    self.whole_place(value);
                }
                self.at(value, variants::written(&of));
                if let Ty::Is(place) = of {
                    self.fill(value, &place);
                    self.new_list(&Ty::Is(place), value);
                }
            }
            _ => {}
        }
        Ty::No
    }

    pub(super) fn let_tuple(&mut self, node: &mut Node) -> Ty {
        let Node::LetTuple {
            names, value, span, ..
        } = &mut *node
        else {
            return Ty::No;
        };
        let want = self.tuple_wanted(*span, names.len());
        let (counted, mark) = (self.counted(value), self.order.len());
        let parts = match parts_of_ref(self.at(value, want.as_ref())) {
            Ty::Is(TypeAnn::Tuple { elements }) => elements,
            _ => Vec::new(),
        };
        for (i, name) in names.iter().enumerate() {
            let ty = parts.get(i).map_or(Ty::No, Ty::of);
            self.bind(name, ty, false);
            self.mark(name, |bound| bound.from = Some((*span, i)));
        }
        self.count_names(counted, mark);
        if self.engine == Engine::Lowering {
            // A type parameter has no value to write here.
            let known = |ty: &TypeAnn| match ty {
                TypeAnn::Named(name) => {
                    self.decls.has_fields(name) || (name != OPEN && Ty::of(ty).int().is_some())
                }
                ty => scalar(ty),
            };
            let ty = parts.into_iter().next().filter(known);
            self.changed |= one_tuple::binding(node, ty);
        }
        Ty::No
    }

    pub(super) fn for_each(&mut self, node: &mut Node) -> Ty {
        let Node::ForEach {
            var,
            collection,
            body,
            span,
            ..
        } = node
        else {
            return Ty::No;
        };
        let from: Binding = (*span, 0);
        let want = self.variants.of(from).map(variants::list_of);
        let counted = self.counted(collection);
        self.loop_over_given(collection);
        self.lend(collection);
        let of = self.at(collection, want.as_ref());
        self.name_collection(collection, &of);
        self.held_row(var, (&**collection, &of), body);
        let ty = round(of);
        self.loop_body(var, ty, body, Some(from), counted)
    }

    /// The type of a literal with parts, at a place of type `want`.
    pub(super) fn collection(&mut self, node: &mut Node, want: Option<&TypeAnn>) -> Ty {
        let part = want.and_then(variants::element_of);
        match node {
            Node::Tuple { elements, .. } => {
                let parts = elements.iter_mut().enumerate();
                let parts = parts.map(|(i, e)| match self.at(e, variants::part(want, i)) {
                    Ty::Lit if above_i64(e) => TypeAnn::Named("u64".to_string()),
                    _ if want.is_none() && self.whole_constant(e) => {
                        TypeAnn::Named("u64".to_string())
                    }
                    ty => ty.ann(),
                });
                let elements: Vec<TypeAnn> = parts.collect();
                self.ones |= elements.len() == 1;
                Ty::Is(TypeAnn::Tuple { elements })
            }
            Node::ArrayLit { elements, span } => {
                // No build stores a float in a list that grows.
                if !matches!(want, Some(TypeAnn::Array { .. })) {
                    elements.iter().for_each(|part| self.whole_place(part));
                }
                let made: Vec<_> = elements.iter().map(|e| self.made(e)).collect();
                let types = elements.iter_mut().map(|e| self.at(e, part.as_ref()));
                let types: Vec<Ty> = types.collect();
                self.unheld_beside(&elements.iter().collect::<Vec<_>>(), &types, &made);
                for pair in types.windows(2) {
                    self.join_sums(&pair[0], &pair[1], *span);
                }
                match types.into_iter().reduce(merge) {
                    Some(ty) => generic("array", vec![ty.ann()]),
                    None => Ty::No,
                }
            }
            Node::SetLit { elements, .. } => {
                for element in elements {
                    let ty = self.at(element, part.as_ref());
                    self.text_key(element, &ty, part.as_ref());
                }
                Ty::No
            }
            Node::MapLit { entries, .. } => {
                let place = want.and_then(key_of);
                for (key, value) in entries {
                    let ty = self.expr(key);
                    self.text_key(key, &ty, place);
                    self.at(value, part.as_ref());
                }
                Ty::No
            }
            _ => Ty::No,
        }
    }

    /// `value` goes into a place of the type `place`: each open shift gets the type, and each
    /// integer in a literal of it that is not narrower than the written type of its part the cast.
    pub(super) fn fill(&mut self, value: &mut Node, place: &TypeAnn) {
        self.unheld_placed(value, place);
        self.heap_place(value, place);
        self.float_place(value, place);
        self.truth_place(value, place);
        self.settle(value, place);
        self.fill_in(value, place);
    }

    /// [`Self::fill`] for a part that an engine reads as it is written.
    pub(super) fn part(&mut self, value: &mut Node, place: &TypeAnn) {
        self.settle(value, place);
        self.part_in(value, place);
    }

    fn fill_in(&mut self, value: &mut Node, place: &TypeAnn) {
        self.set_elements(value, place);
        self.float_entries(value, place);
        // A fixed array of floats only: a list that grows keeps its whole numbers, no build
        // stores a float in it.
        if let (TypeAnn::Array { element, .. }, Node::ArrayLit { elements, .. }) =
            (place, &mut *value)
        {
            if is_float(element) {
                for part in elements {
                    if is_f32(element) {
                        self.round_once(part);
                    }
                    self.part_as_float(part);
                }
            }
        }
        if let TypeAnn::Tensor { dtype, .. } = place {
            if dtype.eq_ignore_ascii_case("f32") {
                self.round_once(value);
            }
            self.cut_tensor(value, dtype);
        }
        for end in Self::ends(value) {
            self.fill_in(end, place);
        }
        for (part, ty) in self.parts(value, place) {
            self.part_in(part, &ty);
        }
    }

    fn part_in(&mut self, value: &mut Node, place: &TypeAnn) {
        let place = self.decls.resolve(place);
        let Some(to) = int_of(&place) else {
            self.truth_place(value, &place);
            return self.fill_in(value, &place);
        };
        if to.bits() == 64 || self.engine == Engine::Updates {
            return;
        }
        // The parts are typed already: a copy gives the type once more.
        let ty = self.expr(&mut value.clone());
        match ty.int() {
            Some(from) if from != to && (from.bits() >= to.bits() || loses_sign(from, to)) => {
                self.cast(value, &place)
            }
            None if ty == Ty::Lit => self.cut_literals(value, &place),
            _ => {}
        }
    }

    /// The expressions that give a group, a block, an `if` or a `match` its value.
    pub(super) fn ends(value: &mut Node) -> Vec<&mut Node> {
        match value {
            Node::Paren(inner, _) => vec![&mut **inner],
            Node::Block { stmts, .. } => stmts.last_mut().into_iter().collect(),
            Node::If {
                then_branch,
                else_branch: Some(branch),
                ..
            } => then_branch
                .last_mut()
                .into_iter()
                .chain(branch.last_mut())
                .collect(),
            Node::Match { arms, .. } => arms.iter_mut().map(|arm| &mut arm.body).collect(),
            _ => Vec::new(),
        }
    }

    /// The parts of a literal of the type `place`, each with the type of its own place.
    pub(super) fn parts<'v>(
        &self,
        value: &'v mut Node,
        place: &TypeAnn,
    ) -> Vec<(&'v mut Node, TypeAnn)> {
        match (value, place) {
            (Node::ArrayLit { elements, .. }, _) => match element(Ty::Is(place.clone())) {
                Ty::Is(of) => elements.iter_mut().map(|part| (part, of.clone())).collect(),
                _ => Vec::new(),
            },
            (Node::MapLit { entries, .. }, TypeAnn::Generic { args, .. }) if args.len() == 2 => {
                let pair = |(key, part)| [(key, args[0].clone()), (part, args[1].clone())];
                entries
                    .iter_mut()
                    .map(|(k, v)| (k, v))
                    .flat_map(pair)
                    .collect()
            }
            (Node::Tuple { elements, .. }, TypeAnn::Tuple { elements: types }) => {
                elements.iter_mut().zip(types.iter().cloned()).collect()
            }
            (Node::Call { callee, args, span }, TypeAnn::Generic { args: types, .. }) => {
                let at = match callee.as_str() {
                    "Some" | "Ok" => 0,
                    "Err" => 1,
                    _ => return Vec::new(),
                };
                match (
                    types.get(at),
                    &mut args[..],
                    self.decls.callee(callee, *span),
                ) {
                    (Some(ty), [part], None) => vec![(part, ty.clone())],
                    _ => Vec::new(),
                }
            }
            _ => Vec::new(),
        }
    }
}
