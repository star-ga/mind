// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An `i64` that can be the word of a text, a list or a record: std gives a key or a value of a
//! collection as a word (`map_key_at`, `vec_get`), and release 0.10.8 built a program that hands
//! such a word back to a map. That program builds with a warning until release 0.11.

use super::super::calls::std_fn;
use super::super::types::{Ty, is_float};
use super::Stores;
use crate::ast::{Literal, Node, TypeAnn};
use crate::diagnostics::judged;
use crate::doc::render_type;
use crate::eval::lower::map_methods::keyed;
use crate::type_checker::TYPE_ERR_CODE;

impl Stores<'_> {
    /// Report `text`, the refusal of the argument `arg` of the type `found` in a place of the type
    /// `place`: a warning where the value can be the word that the place takes.
    pub(super) fn report_word(
        &mut self,
        (arg, found): (&Node, &Ty),
        place: Option<&TypeAnn>,
        text: String,
    ) {
        let other = place.is_some_and(|place| self.is_read_of_another(arg, place));
        // A whole number in the place of a float is converted, so it is right.
        let converted = place.is_some_and(is_float);
        let sure = other || !holds_a_word(found) || is_a_number(arg) && !converted;
        let (text, code) = judged(sure, text, TYPE_ERR_CODE);
        self.report(text, arg.span(), code);
    }

    /// The value of a map literal of the type `of`, where that holds floats: the same words as for
    /// `insert`.
    pub(in super::super) fn float_entry(&mut self, of: &TypeAnn, value: &Node, found: &Ty) {
        let Some((_, [_, place])) = keyed(of) else {
            return;
        };
        if is_float(place) && self.other_class(place, found) {
            let (of, to) = (render_type(of), render_type(place));
            let from = match found {
                Ty::Is(ty) | Ty::Free(ty) => render_type(ty),
                _ => "i64".to_string(),
            };
            let text = format!(
                "a `{of}` takes a value of type `{to}`, and this value has the type `{from}`; \
                 write `(..) as {to}`"
            );
            self.report_word((value, found), Some(place), text);
        }
    }

    /// Whether `arg` reads a list or a map of records with another count of fields than the record
    /// `place`. A declared number or text tells nothing: a list of `i64` can hold addresses.
    fn is_read_of_another(&mut self, arg: &Node, place: &TypeAnn) -> bool {
        let part = match arg {
            Node::Paren(inner, _) => return self.is_read_of_another(inner, place),
            Node::IndexAccess { receiver, .. } => self.quiet(receiver).element(),
            _ => {
                let mut reads = self.small_reads.iter();
                let read = reads.find(|(at, _)| *at == arg.span());
                read.map_or(Ty::Unknown, |(_, ty)| Ty::Is(ty.clone()))
            }
        };
        let (Ty::Is(part) | Ty::Free(part)) = part else {
            return false;
        };
        let (a, b) = (self.count_of_fields(&part), self.count_of_fields(place));
        a != 0 && b != 0 && a != b
    }

    /// The count of the fields of the record `ty`, 0 where it is no record of the program.
    fn count_of_fields(&self, ty: &TypeAnn) -> usize {
        let TypeAnn::Named(name) = ty else { return 0 };
        self.fields.keys().filter(|(of, _)| of == name).count()
    }
}

/// Whether a value of this type has the width of a word. A name that began as `0` can have got a
/// word since.
fn holds_a_word(found: &Ty) -> bool {
    match found {
        Ty::Int | Ty::High => true,
        Ty::Is(ty) | Ty::Free(ty) => {
            matches!(render_type(ty).as_str(), "i64" | "u64" | "usize")
        }
        Ty::Unknown | Ty::Never | Ty::Float => false,
    }
}

/// The functions of std that give a length.
const LENGTHS: [(&str, &str); 3] = [
    ("std.vec", "vec_len"),
    ("std.map", "map_len"),
    ("std.string", "string_len"),
];

/// Whether the text of `arg` alone shows a number: a literal, a length, or a calculation of them.
fn is_a_number(arg: &Node) -> bool {
    match arg {
        // A name is a literal of this tree, and it can hold a word.
        Node::Lit(Literal::Ident(_), _) => false,
        Node::Lit(..) => true,
        Node::Paren(inner, _) => is_a_number(inner),
        Node::Neg { operand, .. } | Node::Not { operand, .. } => is_a_number(operand),
        Node::Binary { left, right, .. } => is_a_number(left) && is_a_number(right),
        Node::MethodCall { method, .. } => method == "len",
        // A function of the program with such a name can give a word.
        Node::Call { callee, span, .. } => LENGTHS
            .iter()
            .any(|(module, name)| std_fn(module, name, callee, *span)),
        _ => false,
    }
}
