// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record at a place that a declaration gives one type: which record of another name is read
//! rightly there (see [`super`]). The layout counts, the types of the fields in their order, not
//! the field names. A record with a field of another type gets a warning; it is refused only where
//! the next lines read that field of it (`certain`). A value of a plain enum is its number.

use crate::ast::{Node, Span, TypeAnn};

use crate::eval::lower::fixed_array_struct::struct_field_width;

use super::super::borders::refused;
use super::super::facts::{Decls, Env, Fact};
use super::super::kinds::SCALAR_NAMES;
use super::super::{Refused, RefusedKind};
use super::bare;
use super::other::named_elsewhere;
use super::type_names::Judge;

/// Is `ty` an integer of 64 bits, a word that may hold an address?
fn is_wide(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI64 => true,
        TypeAnn::Named(name) => matches!(name.as_str(), "i64" | "u64" | "usize" | "isize"),
        _ => false,
    }
}

/// Is `ty` a float? A slot holds either width as the bits of an `f64`.
fn is_float(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => true,
        TypeAnn::Named(name) => matches!(name.as_str(), "f32" | "f64"),
        _ => false,
    }
}

/// The growing collection of std that `name` spells, with or without its element types.
fn collection(name: &str) -> Option<&'static str> {
    match bare(name) {
        "Vec" => Some("Vec"),
        "Map" | "map" => Some("Map"),
        _ => None,
    }
}

/// What a value of one record type gives where another one is declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Read {
    /// Each part of the declared type is at its place.
    Right,
    /// A field has another type, or may have: a warning.
    Warned,
    /// Another word, as an enum with other variants: refused. A record is never this.
    Wrong,
}

/// The type that `&T` refers to, or `ty`: a reference holds the handle of its value.
fn referred(ty: &TypeAnn) -> &TypeAnn {
    match ty {
        TypeAnn::Ref { target, .. } => referred(target),
        _ => ty,
    }
}

/// Is `name` the head of a type that holds values of one type in a row?
fn is_list(name: &str) -> bool {
    matches!(name, "array" | "set" | "Vec")
}

impl Decls {
    /// [`Self::place_stored`] for a place that a declaration gives one value: also a record of
    /// another layout is judged there.
    pub(in super::super) fn place_slot(
        &self,
        declared: &Fact,
        fact: &Fact,
        value: &Node,
        env: &Env,
    ) {
        self.place_stored(declared, fact, value, env);
        self.whole_at_float(declared, value, env);
        if !self.refuses_other_type(declared, (value, fact), env, Judge::Kinds) {
            self.judge_value(declared, (value, fact), env, Read::Wrong);
        }
    }

    /// [`Self::stores_contradiction`] for such a place.
    pub(in super::super) fn slot_contradiction(
        &self,
        declared: &Fact,
        value: &Node,
        env: &Env,
    ) -> bool {
        self.stores_and_judges(declared, value, env, Read::Wrong)
    }

    /// [`Self::slot_contradiction`] for a parameter of a function of another module: its types are
    /// read here by their names, so a record of another layout only gets a warning there.
    pub(in super::super) fn passed_contradiction(
        &self,
        declared: &Fact,
        value: &Node,
        env: &Env,
    ) -> bool {
        self.stores_and_judges(declared, value, env, Read::Warned)
    }

    fn stores_and_judges(&self, declared: &Fact, value: &Node, env: &Env, most: Read) -> bool {
        let stored = self.stores_contradiction(declared, value, env);
        self.whole_at_float(declared, value, env);
        // Only the place of a value with parts reads the value again.
        if !matches!(declared, Fact::NotStr(_) | Fact::Any) {
            let found = self.value_for(declared, value, env);
            if !self.refuses_other_type(declared, (value, &found), env, Judge::Kinds) {
                self.judge_value(declared, (value, &found), env, most);
            }
        }
        stored
    }

    /// Record `found` at its place. A report that the place has already stays, but a refusal
    /// takes the place of a warning.
    pub(in super::super) fn report(&self, found: Refused) {
        let at = (found.span.start(), found.span.end());
        let mut all = self.misplaced.borrow_mut();
        // The rule of the names says more than another refusal of the place.
        let more = |old: &Refused| found.kind == RefusedKind::Type && old.kind != found.kind;
        let stays = (all.get(&at)).is_some_and(|old| found.warns() || !old.warns() && !more(old));
        if !stays {
            all.insert(at, found);
        }
    }

    /// A value of another type: refused for [`Read::Wrong`], else a warning. `held` is `true` for
    /// a text whose handle a number place takes.
    pub(super) fn report_other(&self, read: Read, held: bool, text: String, span: Span) {
        if read == Read::Wrong {
            self.misplace(Some((text, false)), span);
        } else {
            self.report(refused(RefusedKind::ReadAs(held), span, text));
        }
    }

    /// The fields of the record `name`, of this module or of the module that declares it; `None`
    /// when they are not known, or when modules declare several records of this name.
    pub(super) fn layout(&self, name: &str) -> Option<Vec<(String, TypeAnn)>> {
        if let Some(local) = self.structs.get(name) {
            return local.clone();
        }
        if self.enums.contains_key(name) {
            return None;
        }
        let (names, types) = crate::ir::with_global_enums(|g| {
            let tail = format!(".{name}");
            let all = g.qualified_structs.iter();
            let mut named = all.filter(|(key, _)| key.as_str() == name || key.ends_with(&tail));
            match named.next() {
                Some((_, first)) => named
                    .all(|(_, other)| other == first)
                    .then(|| first.clone()),
                None => g.structs.get(name).cloned(),
            }
        })?;
        let types = types.iter().map(|ty| self.type_from(ty, name));
        Some(names.into_iter().zip(types).collect())
    }

    /// Is a value of the type `b` read rightly as one of the type `a`: each field of `a` at its
    /// place in `b`? A type whose layout is not known is not judged.
    pub(super) fn reads_as(&self, a: &str, b: &str) -> Read {
        self.reads_within(a, b, 0)
    }

    fn reads_within(&self, a: &str, b: &str, depth: usize) -> Read {
        // A bare name that this module does not declare may mean the type of the other one.
        let open = |name: &str| bare(name) == name && !self.structs.contains_key(name);
        // A record that holds its own type is compared to a fixed depth.
        if a == b || depth > 4 || bare(a) == bare(b) && (open(a) || open(b)) {
            return Read::Right;
        }
        if let (Some(x), Some(y)) = (self.layout(a), self.layout(b)) {
            let fields = x.iter().enumerate().map(|(at, (_, t))| {
                // A field that `b` has not is read or written behind its record.
                let same = y.get(at).is_some_and(|(_, u)| {
                    self.same_field(t, u, depth) == Read::Right
                        && self.same_width(t, u)
                        && !named_elsewhere(&x, &y, at)
                });
                match same {
                    true => Read::Right,
                    false => Read::Warned,
                }
            });
            return fields.max().unwrap_or(Read::Right);
        }
        if let (Some(a), Some(b)) = (self.enums.get(a), self.enums.get(b)) {
            // The tag of a value is the place of its variant.
            let mut both = a.iter().zip(b);
            // An enum with parts is an address, one without is a number.
            let parts =
                a.iter().any(|v| !v.payload.is_empty()) == b.iter().any(|v| !v.payload.is_empty());
            let same = parts && b.len() <= a.len() && both.all(|(a, b)| a.payload == b.payload);
            return if same { Read::Right } else { Read::Wrong };
        }
        let declared = |name: &str| self.layout(name).is_some() || self.enums.contains_key(name);
        if declared(a) && declared(b) {
            return Read::Wrong;
        }
        // An enum of another module has no variants to compare here.
        let known = |name: &str| declared(name) || self.is_enum(name);
        match known(a) && known(b) && a.replace("::", ".") != b.replace("::", ".") {
            true => Read::Warned,
            false => Read::Right,
        }
    }

    /// Is `name` an enum of this module or of another one? A key of the registry has its module
    /// in front when two modules use one name.
    pub(super) fn is_enum(&self, name: &str) -> bool {
        self.knows_enum(name) || self.knows_enum(bare(name))
    }

    /// Does the field `path` of the record `a`, read in a record `b`, hold a narrower field of `b`
    /// and what stands behind that one?
    pub(super) fn reads_two_fields(&self, a: &str, b: &str, path: &[&str]) -> bool {
        let ([field], Some((x, y))) = (path, self.layout(a).zip(self.layout(b))) else {
            return false;
        };
        let width = |ty: &TypeAnn| struct_field_width(&self.resolve(ty)).0.min(8);
        let at = x.iter().position(|(name, _)| name == field);
        at.is_some_and(|at| {
            let there = self.read_for(&x, &y, at);
            let next = there.and_then(|there| y.get(there + 1));
            next.is_some_and(|(_, next)| width(next) < width(&x[at].1))
                && there.is_some_and(|there| width(&y[there].1) < width(&x[at].1))
        })
    }

    /// Is the chain of fields `path`, read of a record of the type `b` as of one of the type `a`,
    /// surely another word than the declared one?
    pub(super) fn reads_wrongly(&self, a: &str, b: &str, path: &[&str]) -> bool {
        let (Some(x), Some(y)) = (self.layout(a), self.layout(b)) else {
            return false;
        };
        let Some((field, rest)) = path.split_first() else {
            return false;
        };
        let Some(at) = x.iter().position(|(name, _)| name == field) else {
            return false;
        };
        // A field that `b` has not is read behind its record.
        self.read_for(&x, &y, at).is_none_or(|there| {
            let (t, u) = (&x[at].1, &y[there].1);
            self.is_inline(t) != self.is_inline(u) || self.part_wrong(t, u, rest)
        })
    }

    /// [`Self::reads_wrongly`] behind one field, which has the type `u` and is read as a `t`.
    fn part_wrong(&self, t: &TypeAnn, u: &TypeAnn, rest: &[&str]) -> bool {
        let level = self.same_field(t, u, 0);
        if level == Read::Right {
            return false;
        }
        let (t, u) = (self.resolve(t), self.resolve(u));
        match (referred(&t), referred(&u), rest) {
            (TypeAnn::Named(t), TypeAnn::Named(u), [_, ..])
                if self.layout(t).is_some() && self.layout(u).is_some() =>
            {
                self.reads_wrongly(t, u, rest)
            }
            (TypeAnn::Tuple { elements: t }, TypeAnn::Tuple { elements: u }, [at, rest @ ..]) => {
                let at = at.parse::<usize>().ok();
                at.and_then(|at| t.get(at).map(|t| (t, u.get(at))))
                    .is_some_and(|(t, u)| u.is_none_or(|u| self.part_wrong(t, u, rest)))
            }
            (TypeAnn::Array { element: t, .. }, TypeAnn::Array { element: u, .. }, []) => {
                self.part_wrong(t, u, &[])
            }
            // A handle that is only copied or counted is not read wrongly here.
            (t, u, _) => level == Read::Wrong && !(self.is_handle(t) && self.is_handle(u)),
        }
    }

    /// Is a value of `ty` the address of a text, a record or a collection?
    fn is_handle(&self, ty: &TypeAnn) -> bool {
        match ty {
            TypeAnn::Named(name) => self.names_string(name) || self.layout(name).is_some(),
            TypeAnn::Generic { .. }
            | TypeAnn::Tuple { .. }
            | TypeAnn::Array { .. }
            | TypeAnn::Slice { .. } => true,
            _ => false,
        }
    }

    /// Is `ty` an enum of this module with a payload, whose value is an address?
    fn has_parts(&self, ty: &TypeAnn) -> bool {
        let TypeAnn::Named(name) = ty else {
            return false;
        };
        let all = self.enums.get(name);
        all.is_some_and(|all| all.iter().any(|v| !v.payload.is_empty()))
    }

    /// A field of the type `u` read as one of the type `t`: [`Read::Wrong`] is another word there,
    /// which counts where the field is read.
    fn same_field(&self, t: &TypeAnn, u: &TypeAnn, depth: usize) -> Read {
        let part = |t: &TypeAnn, u: &TypeAnn| self.same_field(t, u, depth);
        let parts = |t: &[TypeAnn], u: &[TypeAnn]| {
            let each = t.iter().zip(u).map(|(t, u)| part(t, u)).max();
            match t.len() == u.len() {
                true => each.unwrap_or(Read::Right),
                false => Read::Wrong,
            }
        };
        let (t, u) = (self.resolve(t), self.resolve(u));
        let (t, u) = (referred(&t), referred(&u));
        let whole = self.is_whole(t) && self.is_whole(u);
        let floats = is_float(t) && is_float(u);
        if t == u || whole || floats || self.is_elsewhere(t) || self.is_elsewhere(u) {
            return Read::Right;
        }
        // An `i64` field holds an enum with parts as it holds a record. A number that is read
        // as such an enum stays another word.
        if is_wide(t) && (self.is_handle(u) || self.has_parts(u)) || is_wide(u) && self.is_handle(t)
        {
            return Read::Warned;
        }
        match (t, u) {
            (TypeAnn::Named(a), TypeAnn::Generic { name: b, .. })
            | (TypeAnn::Generic { name: b, .. }, TypeAnn::Named(a))
                if collection(a).is_some() && collection(a) == collection(b) =>
            {
                Read::Warned
            }
            (TypeAnn::Named(t), TypeAnn::Named(u)) => {
                if self.names_string(t) && self.names_string(u) {
                    Read::Right
                } else if self.layout(t).is_some() && self.layout(u).is_some() {
                    self.reads_within(t, u, depth + 1)
                } else if let Some((a, b)) = self.enums.get(t).zip(self.enums.get(u)) {
                    let read = self.reads_within(t, u, depth + 1);
                    // A variant that both have is at its place: not every value is read wrongly.
                    let shared = a.iter().zip(b).all(|(a, b)| a.payload == b.payload);
                    match shared {
                        true => read.min(Read::Warned),
                        false => read,
                    }
                } else {
                    Read::Wrong
                }
            }
            (TypeAnn::Generic { name: a, args: t }, TypeAnn::Generic { name: b, args: u })
                if a == b || is_list(a) && is_list(b) =>
            {
                parts(t, u)
            }
            (TypeAnn::Generic { name: a, .. }, TypeAnn::Generic { name: b, .. })
                if collection(a).is_some() && collection(a) == collection(b) =>
            {
                Read::Warned
            }
            (TypeAnn::Tuple { elements: t }, TypeAnn::Tuple { elements: u }) => parts(t, u),
            (
                TypeAnn::Array {
                    element: t,
                    length: a,
                },
                TypeAnn::Array {
                    element: u,
                    length: b,
                },
            ) if a == b => part(t, u),
            (TypeAnn::Slice { element: t, .. }, TypeAnn::Slice { element: u, .. }) => part(t, u),
            _ => Read::Wrong,
        }
    }

    /// Is a value of `ty` one whole word that is no handle of this module: an integer, a `bool`,
    /// a raw pointer or a value of a plain enum?
    pub(super) fn is_whole(&self, ty: &TypeAnn) -> bool {
        match ty {
            TypeAnn::ScalarI32 | TypeAnn::ScalarI64 => true,
            TypeAnn::ScalarU32 | TypeAnn::ScalarBool | TypeAnn::RawPtr { .. } => true,
            TypeAnn::Named(name) => match self.enums.get(name) {
                Some(all) => all.iter().all(|v| v.payload.is_empty()),
                None => {
                    !self.structs.contains_key(name)
                        && SCALAR_NAMES.contains(&name.as_str())
                        && !matches!(name.as_str(), "f32" | "f64" | "()")
                }
            },
            _ => false,
        }
    }

    /// Is `ty` a name of another module, or a type parameter: a type with no layout to compare?
    fn is_elsewhere(&self, ty: &TypeAnn) -> bool {
        let TypeAnn::Named(name) = ty else {
            return false;
        };
        !self.enums.contains_key(name)
            && !self.names_string(name)
            && !SCALAR_NAMES.contains(&name.as_str())
            && self.layout(name).is_none()
    }

    /// Are these two values of one struct without fields? Each `E { }` is the address 0, so the
    /// comparison of the addresses is right. A number that a cast made one keeps its value.
    pub(in super::super) fn are_fieldless(&self, facts: &[Option<Fact>; 2]) -> bool {
        let [Some(Fact::Record(a)), Some(Fact::Record(b))] = facts else {
            return false;
        };
        a == b && self.layout(a).is_some_and(|fields| fields.is_empty())
    }
}
