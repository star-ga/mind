// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which value is surely of another kind than the declared element or key (see [`super`]).

use super::super::borders::named;
use super::super::facts::{CLOSURE_RECORD, Decls, Fact};
use super::super::kinds::{Family, Num};
use super::super::slots::struct_key;
use super::bare;
use super::declared::Read;
use super::layout_class::surely_apart;

/// The handle records of std: what they hold is not written in their name.
const HANDLES: &[&str] = &["Vec", "Map", "Set", "String", "string"];

/// How a message names a text, and a place for a number.
pub(super) const A_STRING: &str = "a string";
pub(super) const A_NUMBER: &str = "a number";

/// Does a text get a warning where the number type `num` is declared? A word of 64 bits can hold
/// the handle of a text, and std reads the text by it. A whole entry of `i64` is left to the type
/// check, which names that text; it does not look at the other types of 64 bits.
fn text_warns(num: Num, part: bool) -> bool {
    match num {
        Num::Is("i64") => part,
        Num::Is("()" | "char") => false,
        Num::Is(_) => true,
        _ => false,
    }
}

/// Is `num` an integer narrower than a word? It keeps only a part of the handle of a text.
fn cuts_handle(num: Num) -> bool {
    matches!(num, Num::Is("i8" | "i16" | "i32" | "u8" | "u16" | "u32"))
}

/// Are the elements of the type `u8`, `i8` or `char`? Each has a word of its own in a list, and a
/// text has one byte for each.
fn is_byte(element: &Fact) -> bool {
    matches!(element, Fact::NotStr(_)) && matches!(element.num(), Num::Is("u8" | "i8" | "char"))
}

/// May a list whose elements have `element` hold the bytes of a text: bytes, or no known type?
fn may_be_bytes(element: &Fact) -> bool {
    match element {
        Fact::Never | Fact::Unknown | Fact::Any | Fact::MaybeStr => true,
        Fact::NotStr(_) => matches!(element.num(), Num::Open | Num::Is("u8" | "i8" | "char")),
        _ => false,
    }
}

impl Decls {
    /// How a message names the kind of `fact`; `None` when the kind is not surely known.
    pub(super) fn kind_name(&self, fact: &Fact) -> Option<String> {
        match fact {
            Fact::Str(_) => Some("a string".to_string()),
            Fact::Tuple(parts, _) if parts.is_empty() => Some("`()`".to_string()),
            Fact::Tuple(parts, _) => Some(format!("a tuple of {}", parts.len())),
            Fact::Sum(_, _, family) => Some(match family.0.0 {
                Family::Option => "an `Option`".to_string(),
                Family::Result => "a `Result`".to_string(),
                Family::Open => "an `Option` or a `Result`".to_string(),
            }),
            Fact::Record(name) | Fact::Boxed(name) => {
                if name.starts_with(CLOSURE_RECORD) {
                    return Some("a closure".to_string());
                }
                let own = self.knows_struct(name) || self.knows_enum(name);
                let handle = HANDLES.contains(&struct_key(name));
                named(fact).filter(|_| own && !handle)
            }
            Fact::Enum(..) | Fact::Map(..) => named(fact),
            Fact::Elems(element, _) if **element != Fact::Never => Some("an array".to_string()),
            Fact::Vec(_) => named(fact),
            _ => None,
        }
    }

    /// The first pair of parts of `want` and `found` that are surely of two kinds. Two records
    /// count from `level` on: a refusal, or only a warning. A text for a number or for a list
    /// counts only for a warning, but for a whole entry of a narrower integer. `part` is `true`
    /// inside a tuple, an `Option` or a `Result`.
    pub(super) fn clash(
        &self,
        want: &Fact,
        found: &Fact,
        level: Read,
        part: bool,
    ) -> Option<(String, String)> {
        let two = || self.kind_name(want).zip(self.kind_name(found));
        // A kind of the class of the place is never more than a warning. A part of a tuple or of
        // `Some`, `Ok`, `Err` can still be of another class.
        let cut = !part && matches!(found, Fact::Str(_)) && cuts_handle(want.num());
        if level == Read::Wrong && !cut && !surely_apart(want, found) {
            let each = |(a, b): (&Fact, &Fact)| self.clash(a, b, level, true);
            return match (want, found) {
                (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).find_map(each),
                (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => each((a, b)).or_else(|| each((e, f))),
                _ => None,
            };
        }
        match (want, found) {
            (Fact::NotStr(_), Fact::Str(_))
                if cut || level == Read::Warned && text_warns(want.num(), part) =>
            {
                let number = match want.num() {
                    Num::Is("bool") => "a `bool`",
                    // The help of a handle is for a place that holds all of it.
                    num if cuts_handle(num) => "a number narrower than a handle",
                    _ => A_NUMBER,
                };
                Some((number.to_string(), A_STRING.to_string()))
            }
            // Else a number element and an enum element are judged as each other place of theirs.
            (Fact::NotStr(_) | Fact::Enum(..), _) => None,
            (Fact::Tuple(a, _), _) if a.is_empty() => None,
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() == b.len() => a
                .iter()
                .zip(b)
                .find_map(|(a, b)| self.clash(a, b, level, true)),
            (Fact::Sum(a, e, f), Fact::Sum(b, g, h)) => {
                let families = [f.0.0, h.0.0];
                let apart = families[0] != families[1] && !families.contains(&Family::Open);
                if apart {
                    return two();
                }
                let ok = self.clash(a, b, level, true);
                ok.or_else(|| self.clash(e, g, level, true))
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => {
                self.clash(a, b, level, part)
            }
            (Fact::Map(a, k), Fact::Map(b, l)) => {
                let key = self.clash(&k.0, &l.0, level, part);
                key.or_else(|| self.clash(a, b, level, part))
            }
            // A packed array of bytes may be the text; a list of them is not.
            (Fact::Str(_), Fact::Elems(of, _) | Fact::Vec(of))
                if level == Read::Warned && (is_byte(of) || !may_be_bytes(of)) =>
            {
                Some("a string".to_string()).zip(self.kind_name(found))
            }
            (Fact::Str(_), Fact::Str(_) | Fact::Elems(_, _) | Fact::Vec(_)) => None,
            // The fact of a name that is `{}`: an empty set too.
            (Fact::Elems(_, _), Fact::Map(of, _)) if **of == Fact::Unknown => None,
            (Fact::Record(a) | Fact::Boxed(a), Fact::Record(b) | Fact::Boxed(b)) => {
                // An enum named with its module has no name above; it still gets the warning.
                let known = |name: &str| self.knows_struct(name) || self.is_enum(name);
                let keyed = level == Read::Warned
                    && (a.contains([':', '.']) || b.contains([':', '.']))
                    && known(a)
                    && known(b);
                let keyed = keyed.then(|| named(want).zip(named(found))).flatten();
                two().or(keyed).filter(|_| self.reads_as(a, b) >= level)
            }
            (Fact::Record(a) | Fact::Boxed(a), Fact::Enum(b, _)) => {
                two().filter(|_| bare(a) != bare(&b.name))
            }
            // An own enum of the name `Option` or `Result` beside the built-in one, either way.
            (Fact::Boxed(a) | Fact::Record(a), Fact::Sum(..))
            | (Fact::Sum(..), Fact::Boxed(a) | Fact::Record(a))
                if matches!(struct_key(a), "Option" | "Result") =>
            {
                None
            }
            _ => two(),
        }
    }
}
