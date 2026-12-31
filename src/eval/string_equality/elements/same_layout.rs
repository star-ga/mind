// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is each field of a declared record at its place in the record that is given, with the same type?
//! The two layouts are compared, never what the program reads of them.

use std::cell::RefCell;
use std::collections::BTreeSet;

use crate::ast::{Node, TypeAnn};
use crate::eval::lower::fixed_array_struct::struct_field_width;

use super::super::facts::{Decls, Env, Fact};
use super::super::kinds::{Family, Num};
use super::super::misfit::shown;
use super::bare;
use super::declared::Read;
use super::open_lists::is_untyped;
use super::type_names::{Judge, is_collection, is_open, may_be_text};
use super::unseen::is_unseen;

/// The pairs of records whose fields are still to compare.
type Open = RefCell<Vec<(String, String)>>;
/// The fields of a record in their order.
type Fields = [(String, TypeAnn)];

/// Is a number of the type `b` the same word as one of the type `a`: kind, width and sign? A whole
/// number that the source writes stands in 64 bits.
fn same_number(a: Num, b: Num) -> bool {
    let word = |name: &'static str| match name {
        "isize" => "i64",
        "usize" => "u64",
        name => name,
    };
    match (a, b) {
        (Num::Is(a), Num::Is(b)) => word(a) == word(b),
        (Num::Is(a), Num::Literal(..)) => matches!(word(a), "i64" | "u64"),
        (Num::Is(a), Num::Float) => a == "f64",
        _ => true,
    }
}

impl Fact {
    /// Can a value with this fact, which has several types, be a record, and is it known which?
    pub(super) fn is_some_record(&self) -> bool {
        matches!(self, Fact::Mixed(ways) if ways.iter().any(|way| way != OTHER))
    }
}

/// Is there a record in `fact`?
pub(in super::super) fn holds_record(fact: &Fact) -> bool {
    match fact {
        Fact::Record(name) => !is_collection(name),
        Fact::Mixed(_) => fact.is_some_record(),
        Fact::Elems(of, _) | Fact::Vec(of) => holds_record(of),
        Fact::Map(of, key) => holds_record(of) || holds_record(&key.0),
        Fact::Sum(ok, err, _) => holds_record(ok) || holds_record(err),
        Fact::Tuple(parts, _) => parts.iter().any(holds_record),
        _ => false,
    }
}

/// In the names of [`Fact::Mixed`]: a value that is no record, and more records than [`NAMED`].
pub(super) const OTHER: &str = "";
pub(super) const MANY: &str = "*";

/// What [`Decls::has_cast`] looks for.
#[derive(Clone, Copy)]
pub(super) enum Cast {
    Moves,
    Reads,
}

impl Decls {
    /// The first field of the record `a` that the record `b` has with another type, at another
    /// place, or not at all, as `A.x`. A record whose fields are not known is not judged.
    pub(super) fn other_field(&self, a: &str, b: &str) -> Option<String> {
        self.first_other(RefCell::new(vec![(a.to_string(), b.to_string())]))
    }

    /// Has the record in `from` a field of the one in `to` at another place (`Cast::Moves`), or a
    /// value of another kind at the place of one (`Cast::Reads`)? A cast says of a value what its
    /// type does not say, but it moves no field and makes no number of a text.
    pub(super) fn has_cast(&self, is: Cast, to: &Fact, from: &Fact) -> bool {
        let part = |a: &Fact, b: &Fact| self.has_cast(is, a, b);
        match (to, from) {
            (Fact::Record(a), Fact::Record(b)) if !self.one_record(a, b) => {
                let Some((x, y)) = self.layout(a).zip(self.layout(b)) else {
                    return false;
                };
                let named = |at: usize| y.iter().any(|(name, _)| *name == x[at].0);
                (0..x.len()).any(|at| match (is, self.read_for(&x, &y, at)) {
                    (Cast::Moves, there) => there.is_none() && named(at),
                    (Cast::Reads, Some(there)) => !self.casts_to(&x[at].1, &y[there].1),
                    (Cast::Reads, None) => false,
                })
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => part(a, b) || part(&k.0, &l.0),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => part(a, b) || part(e, f),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).any(|(a, b)| part(a, b)),
            _ => false,
        }
    }

    /// Does a cast of a record read a field of the type `found` right as one of the type `want`:
    /// the same word, or a whole number of the same width, as a cast of the number does? The
    /// records behind the word have one layout too.
    fn casts_to(&self, want: &TypeAnn, found: &TypeAnn) -> bool {
        let width = |ty: &TypeAnn| struct_field_width(&self.resolve(ty)).0;
        let (a, b) = (self.typed_fact(want), self.typed_fact(found));
        let whole = |fact: &Fact| matches!(fact.num(), Num::Is(name) if !name.starts_with('f'));
        let open = Open::default();
        whole(&a) && whole(&b) && width(want) == width(found)
            || self.same_word(&a, &b, &open) && self.first_other(open).is_none()
    }

    /// [`Self::other_field`] for the records in two types with parts of one form.
    pub(super) fn other_field_in(&self, want: &Fact, found: &Fact) -> Option<String> {
        let part = |a: &Fact, b: &Fact| self.other_field_in(a, b);
        match (want, found) {
            (Fact::Record(a), Fact::Record(b)) if !self.one_record(a, b) => self.other_field(a, b),
            (Fact::Record(_), Fact::Mixed(ways)) => {
                let mut ways = ways.iter().map(|way| Fact::Record(way.clone()));
                ways.find_map(|found| part(want, &found))
            }
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => part(a, b).or_else(|| part(&k.0, &l.0)),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => part(a, b).or_else(|| part(e, f)),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).find_map(|(a, b)| part(a, b)),
            _ => None,
        }
    }

    /// Is there a record in `found` where `want` has one of another layout, or a known one for a
    /// record that nobody can tell?
    fn has_other_record(&self, want: &Fact, found: &Fact) -> bool {
        let part = |a: &Fact, b: &Fact| self.has_other_record(a, b);
        match (want, found) {
            (Fact::Record(a), Fact::Record(b)) if is_unseen(a) || is_unseen(b) => a != b,
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => part(a, b) || part(&k.0, &l.0),
            (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => part(a, b) || part(e, f),
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).any(|(a, b)| part(a, b)),
            _ => self.other_field_in(want, found).is_some(),
        }
    }

    /// How a value that is one of the records `ways` is read as `want`: the program can take each
    /// way, so the worst one counts.
    pub(super) fn each_way(&self, want: &Fact, ways: &BTreeSet<String>) -> Read {
        let each = ways.iter().map(|way| match way.as_str() {
            OTHER | MANY => Read::Warned,
            _ => self.other_type(want, &Fact::Record(way.clone()), Judge::Names),
        });
        each.max().unwrap_or(Read::Right)
    }

    /// How a value with `found` goes into a list that holds one of the records `ways` already: it
    /// is read as the first of them, which nobody knows here.
    pub(super) fn some_way(&self, ways: &BTreeSet<String>, found: &Fact) -> Read {
        let known = ways
            .iter()
            .filter(|way| ![OTHER, MANY].contains(&way.as_str()));
        let read = |way: &String| Fact::Record(way.clone());
        let each = known.map(|way| self.other_type(&read(way), found, Judge::Names));
        each.min().unwrap_or(Read::Right)
    }

    /// Judge `value`, stored into a collection whose element type `want` nobody writes: its first
    /// values say which record each read takes. Each way of an `if` or a `match` is judged.
    pub(super) fn refuses_other_record(&self, want: &Fact, value: &Node, env: &Env) -> bool {
        if !holds_record(want) {
            return false;
        }
        let found = self.value_for(want, value, env);
        let ways = matches!(found, Fact::Mixed(_) | Fact::MaybeStr)
            || matches!(want, Fact::Mixed(_))
            || is_untyped(want, &found);
        (ways || self.has_other_record(want, &found))
            && self.refuses_other_type(want, (value, &found), env, Judge::Names)
    }

    /// Do the parts of a tuple not stand where the record `a` has its fields?
    pub(super) fn other_parts(&self, a: &str, parts: &[Fact]) -> bool {
        let Some(fields) = self.layout(a) else {
            return false;
        };
        let open = Open::default();
        let mut parts = parts.iter();
        let same = fields.iter().all(|(_, ty)| {
            let want = self.typed_fact(ty);
            let found = parts.next();
            found.is_some_and(|found| self.same_word(&want, found, &open))
        });
        !same || self.first_other(open).is_some()
    }

    /// Has the record `a` a field of 8 bytes with the type of the part for each of `parts`, where
    /// a tuple has that part?
    pub(super) fn has_the_parts(&self, a: &str, parts: &[Fact]) -> bool {
        let fields = self.layout(a).unwrap_or_default();
        let open = Open::default();
        let mut fields = fields.iter();
        let same = parts.iter().all(|want| {
            fields.next().is_some_and(|(_, ty)| {
                let whole = !self.is_inline(ty) && struct_field_width(&self.resolve(ty)).0 == 8;
                whole && self.same_word(want, &self.typed_fact(ty), &open)
            })
        });
        same && self.first_other(open).is_none()
    }

    /// Compare each pair of records one time, at any depth: a record can hold its own type.
    fn first_other(&self, open: Open) -> Option<String> {
        let mut seen = BTreeSet::new();
        loop {
            let pair = open.borrow_mut().pop()?;
            if !seen.insert(pair.clone()) {
                continue;
            }
            if let Some(field) = self.first_field(&pair.0, &pair.1, &open) {
                return Some(format!("{}.{field}", shown(&pair.0)));
            }
        }
    }

    fn first_field(&self, a: &str, b: &str, open: &Open) -> Option<String> {
        let (x, y) = self.layout(a).zip(self.layout(b))?;
        let mut fields = x.iter().enumerate();
        let other = fields.find(|(at, _)| !self.same_word_at(&x, &y, *at, open))?;
        Some(other.1.0.clone())
    }

    /// Does a read of the field `field` of the record `a` give another word in the record `b`?
    pub(super) fn is_apart(&self, a: &str, b: &str, field: &str) -> bool {
        let Some((x, y)) = self.layout(a).zip(self.layout(b)) else {
            return true;
        };
        let open = Open::default();
        let at = x.iter().position(|(name, _)| name == field);
        at.is_some_and(|at| {
            !self.same_word_at(&x, &y, at, &open) || self.first_other(open).is_some()
        })
    }

    /// Does the record with the fields `y` have the same word where the one with the fields `x` has
    /// its field `at`?
    fn same_word_at(&self, x: &Fields, y: &Fields, at: usize, open: &Open) -> bool {
        // The field that starts at the same byte and has no other place by its name.
        let Some(there) = self.read_for(x, y, at) else {
            return false;
        };
        let (t, u) = (&x[at].1, &y[there].1);
        let width = |ty: &TypeAnn| struct_field_width(&self.resolve(ty)).0;
        // An array with a written length stands in the record itself.
        let inline = [t, u].map(|ty| self.is_inline(ty));
        inline[0] == inline[1]
            && (!inline[0] || width(t) == width(u))
            && self.same_word(&self.typed_fact(t), &self.typed_fact(u), open)
    }

    /// Is a value with the type `found` the same word as one of the type `want`? A type that is not
    /// known is no other one.
    fn same_word(&self, want: &Fact, found: &Fact, open: &Open) -> bool {
        if is_open(want) || is_open(found) || may_be_text(want, found) {
            return true;
        }
        let same = |a: &Fact, b: &Fact| self.same_word(a, b, open);
        let list = |fact: &Fact| match fact {
            Fact::Record(name) => is_collection(name),
            fact => matches!(fact, Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..)),
        };
        match (want, found) {
            (Fact::NotStr(_), Fact::NotStr(_)) => same_number(want.num(), found.num()),
            (Fact::Str(_), Fact::Str(_)) | (Fact::Pointer(_), Fact::Pointer(_)) => true,
            (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => same(a, b),
            (Fact::Map(a, k), Fact::Map(b, l)) => same(a, b) && same(&k.0, &l.0),
            // A collection of std without a written element type.
            (Fact::Record(name), _) | (_, Fact::Record(name)) if is_collection(name) => {
                list(want) && list(found)
            }
            (Fact::Record(a), Fact::Record(b)) if is_unseen(b) => is_unseen(a),
            (Fact::Record(a), Fact::Record(b)) => {
                if !self.one_record(a, b) {
                    open.borrow_mut().push((a.clone(), b.clone()));
                }
                true
            }
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
            }
            (Fact::Sum(a, e, f), Fact::Sum(b, g, h)) => {
                let families = [f.0.0, h.0.0];
                (families[0] == families[1] || families.contains(&Family::Open))
                    && same(a, b)
                    && same(e, g)
            }
            (Fact::Enum(a, _), Fact::Enum(b, _)) => self.same_numbers(&a.name, &b.name),
            (Fact::Boxed(a), Fact::Boxed(b)) => self.same_enum(a, b),
            _ => false,
        }
    }

    /// Is each variant of the plain enum `b` a number that is one of the plain enum `a`, too?
    fn same_numbers(&self, a: &str, b: &str) -> bool {
        match self.tags(a).zip(self.tags(b)) {
            Some((a, b)) => b.iter().all(|(tag, number)| a.get(tag) == Some(number)),
            None => self.same_enum(a, b),
        }
    }

    /// Is each value of the enum `b` one of the enum `a` with the same parts?
    fn same_enum(&self, a: &str, b: &str) -> bool {
        bare(a) == bare(b) || self.reads_as(a, b) == Read::Right
    }
}
