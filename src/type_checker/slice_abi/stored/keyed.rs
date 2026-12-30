// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The methods of a map and a set: the count and the types of their arguments, and the type of
//! what they give, by the one table of them (`map_methods`).
//!
//! A map keeps every key and value in a word of 64 bits, so a value of another kind would be read
//! back as a number that no line of the program gives.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::call_signature;
use super::lists::unparen;
use super::types::{Ty, integer, is_float, is_handle};
use super::{Stores, Want};
use crate::ast::{Node, Span, TypeAnn};
use crate::diagnostics::{VALUE_CHANGE_CODE, only_warns};
use crate::doc::render_type;
use crate::eval::lower::map_methods::{self, Gives, Method, Part, keyed};
use crate::eval::string_equality::LATER;
use crate::eval::trait_signatures::one_name;
use crate::type_checker::TYPE_ERR_CODE;

/// The one switch of the keys that are a float, a record, a tuple or a list: `true` turns the warning
/// into the refusal of 0.11. Release 0.10 finds such a key by its 64 bits.
const KEY_IS_REFUSED: bool = false;

/// What a word of a map can hold, as far as two types can be told apart.
#[derive(PartialEq)]
pub(super) enum Class {
    Text,
    Float,
    /// An integer or a `bool`.
    Number,
    /// `array`, `map` or `set`, with the class of each part that is known.
    List(String, Vec<Option<Class>>),
    Record,
}

impl Class {
    /// Two records are not told apart here: the layout decides, and the rule of the records reads
    /// it (`eval::string_equality::elements`).
    fn is_apart_from(&self, other: &Class) -> bool {
        match (self, other) {
            (Class::List(a, of_a), Class::List(b, of_b)) => {
                let mut parts = of_a
                    .iter()
                    .zip(of_b)
                    .filter_map(|(a, b)| a.as_ref().zip(b.as_ref()));
                a != b || parts.any(|(a, b)| a.is_apart_from(b))
            }
            _ => self != other,
        }
    }
}

impl Stores<'_> {
    pub(super) fn class(&self, ty: &TypeAnn) -> Option<Class> {
        Some(match ty {
            TypeAnn::Ref { target, .. } => return self.class(target),
            TypeAnn::ScalarBool => Class::Number,
            ty if is_float(ty) => Class::Float,
            ty if integer(ty).is_some() => Class::Number,
            TypeAnn::Generic { name, args } if matches!(name.as_str(), "array" | "map" | "set") => {
                Class::List(name.clone(), args.iter().map(|of| self.class(of)).collect())
            }
            TypeAnn::Named(name) if self.open.contains(name) => return None,
            TypeAnn::Named(name) => {
                let own = self.fields.keys().any(|(owner, _)| owner == name);
                match name.as_str() {
                    "string" | "std.string.String" => Class::Text,
                    // The record of std, or a struct of the program with that name.
                    "String" if !own || self.has_field(name, "addr") => Class::Text,
                    _ if own => Class::Record,
                    _ => return None,
                }
            }
            _ => return None,
        })
    }

    fn has_field(&self, owner: &str, field: &str) -> bool {
        self.fields
            .keys()
            .any(|(of, name)| of == owner && name == field)
    }

    /// Can a value of the type `found` not be one of the type `place`?
    fn other_class(&self, place: &TypeAnn, found: &Ty) -> bool {
        let found = match found {
            Ty::Is(ty) | Ty::Free(ty) => self.class(ty),
            Ty::Float => Some(Class::Float),
            // A whole number is a float too.
            Ty::Int | Ty::High if is_float(place) => None,
            Ty::Int | Ty::High => Some(Class::Number),
            Ty::Unknown | Ty::Never => None,
        };
        self.class(place)
            .zip(found)
            .is_some_and(|(a, b)| a.is_apart_from(&b))
    }

    /// The method of the language that `receiver.method(args)` means for a receiver of the type
    /// `of`: `None` where a function of the program is meant.
    fn keyed_method(&self, kind: &str, method: &str, args: usize, span: Span) -> Option<Method> {
        let found = map_methods::method(kind, method)?;
        let own = |name: &String| {
            let found = call_signature(name, span).map(|(params, _)| params);
            found.is_some_and(|of| of.len() == args + 1 && map_methods::takes_map(&of))
                && !super::calls::std_fn("std.map", name, name, span)
        };
        let meant = found.added || args != found.takes.len();
        let names = map_methods::own_names(kind, method);
        (!meant || !names.iter().any(own)).then_some(found)
    }

    /// Check `receiver.method(args)` where `of` is a map or a set, and give its type. `None`: it
    /// is no such method.
    pub(super) fn keyed(&mut self, of: &Ty, method: &str, args: &[Node], span: Span) -> Option<Ty> {
        let Ty::Is(ty) = of else {
            return None;
        };
        let (kind, parts) = keyed(ty)?;
        let found = self.keyed_method(kind, method, args.len(), span)?;
        let same = TypeAnn::Generic {
            name: kind.to_string(),
            args: parts.to_vec(),
        };
        if args.len() != found.takes.len() {
            // The build warns for a surplus argument of a read, and refuses the rest.
            if !found.added {
                return None;
            }
            let (takes, given) = (found.takes.len(), args.len());
            let text = format!("`{method}` of a {kind} takes {takes} argument(s), not {given}");
            self.report(text, span, TYPE_ERR_CODE);
        }
        let sought = args
            .first()
            .filter(|_| found.takes.first() == Some(&Part::Key));
        let sought = sought.filter(|_| !matches!(method, "insert" | "add"));
        if !args.is_empty() && self.no_key(ty, span, sought) {
            return Some(Ty::Unknown);
        }
        for (at, arg) in args.iter().enumerate() {
            let place = match found.takes.get(at) {
                Some(Part::Key) => &parts[0],
                Some(Part::Value) => &parts[parts.len() - 1],
                Some(Part::Set) => &same,
                None => {
                    self.node(arg, None);
                    continue;
                }
            };
            self.keyed_argument((method, arg), place, found.takes[at], &same);
        }
        let list = |of: &TypeAnn| TypeAnn::Generic {
            name: "array".to_string(),
            args: vec![of.clone()],
        };
        let value = &parts[parts.len() - 1];
        if found.gives == Gives::Values && is_float(value) {
            let text = format!(
                "`values` gives no list of `{}`: read each value with `for k in m` and `m.get(k)`",
                render_type(value)
            );
            self.report(text, span, TYPE_ERR_CODE);
            return Some(Ty::Unknown);
        }
        if matches!(method, "len" | "length") {
            self.lengths.push(span);
        }
        if found.gives != Gives::Number {
            self.given.push(span);
        }
        if found.gives == Gives::Value {
            self.small_reads.push((span, value.clone()));
        }
        Some(match found.gives {
            Gives::Same => Ty::Is(same),
            // As up to now, a narrower place takes the value with a warning.
            Gives::Value => Ty::Is(value.clone()).free(),
            Gives::Keys => Ty::Is(list(&parts[0])),
            Gives::Values => Ty::Is(list(value)),
            Gives::Number => Ty::Is(TypeAnn::ScalarI64),
        })
    }

    /// Report a map or a set of the type `of` whose keys are no numbers, no variants without a
    /// value and no texts: two equal records are two addresses, so a key would not be found. It is
    /// a warning ([`KEY_IS_REFUSED`]), but `true` where the key `sought` is a record that the
    /// source makes new there: no map has it.
    pub(super) fn no_key(&mut self, of: &TypeAnn, at: Span, sought: Option<&Node>) -> bool {
        let Some((kind, parts)) = keyed(of) else {
            return false;
        };
        let key = &parts[0];
        let float = is_float(key);
        let why = if float {
            "two floats that print alike can differ, and `NaN` equals no key"
        } else if self.class(key) != Some(Class::Text) && is_handle(key, false, self.fields) {
            "two equal values are two addresses, so an equal key is not found"
        } else {
            return false;
        };
        let text = format!(
            "a {kind} has no keys of type `{}`: {why}; use a whole number or a text as the key",
            render_type(key)
        );
        let new = |node: &Node| {
            matches!(
                unparen(node),
                Node::StructLit { .. } | Node::Tuple { .. } | Node::ArrayLit { .. }
            )
        };
        let refused = KEY_IS_REFUSED || !float && sought.is_some_and(new);
        match refused {
            true => self.report(text, at, TYPE_ERR_CODE),
            false => self.report(text + LATER, at, VALUE_CHANGE_CODE),
        }
        refused
    }

    /// Check the key `arg` that the function `callee` of std gets for the collection `of`: the
    /// functions `map_..` find a key of a map with text keys by its bytes, as the methods do.
    pub(super) fn named_key(
        &mut self,
        (callee, span): (&str, Span),
        of: Option<&Ty>,
        (arg, found): (&Node, &Ty),
    ) {
        let Some(Ty::Is(of)) = of else {
            return;
        };
        let Some((_, parts)) = keyed(of) else {
            return;
        };
        let names = ["map_get", "map_insert", "map_contains_key"];
        let named = names
            .iter()
            .any(|n| super::calls::std_fn("std.map", n, callee, span));
        let text = self.class(&parts[0]) == Some(Class::Text);
        let stored = super::calls::std_fn("std.map", "map_insert", callee, span);
        let sought = Some(arg).filter(|_| !stored);
        if named && !self.no_key(of, span, sought) && text && self.other_class(&parts[0], found) {
            let text = format!(
                "`{callee}` of a `{}` takes a text as the key",
                render_type(of)
            );
            self.report(text, arg.span(), TYPE_ERR_CODE);
        }
    }

    /// Check one argument against the type `place` of its part.
    fn keyed_argument(
        &mut self,
        (method, arg): (&str, &Node),
        place: &TypeAnn,
        part: Part,
        same: &TypeAnn,
    ) {
        let want = Want {
            ty: place,
            place: super::ELEMENT,
        };
        let word = *place == TypeAnn::ScalarI64;
        let literal = matches!(arg, Node::MapLit { .. } | Node::SetLit { .. });
        let reported = self.errs.len();
        let found = self.node(arg, (word || literal).then_some(want));
        if part != Part::Set {
            let at = usize::from(part == Part::Value);
            self.warn_part(
                Some(&Ty::Is(same.clone())),
                (kind_of(same), at),
                (arg, &found),
            );
        }
        // One refusal for one argument is enough; a warning before it does not stand for it.
        if self.errs[reported..].iter().any(|e| !only_warns(e.code)) {
            return;
        }
        // A text that `insert` or `add` puts where a number is declared has the rule of each
        // collection: a warning, and a refusal where a next line reads it as a text.
        let number = self.class(place) == Some(Class::Number);
        let text =
            matches!(&found, Ty::Is(ty) | Ty::Free(ty) if self.class(ty) == Some(Class::Text));
        if number && text && matches!(method, "insert" | "add") {
            return;
        }
        let empty = matches!(arg, Node::MapLit { entries, .. } if entries.is_empty());
        let unknown = part == Part::Set && found == Ty::Unknown;
        let to = render_type(place);
        if unknown && !empty && !matches!(arg, Node::SetLit { .. }) {
            let text = format!(
                "`{method}` takes a `{to}`, and the type of this value is not known: bind it \
                 to a name with the written type first"
            );
            self.report(text, arg.span(), TYPE_ERR_CODE);
        } else if self.other_class(place, &found) {
            let from = match &found {
                Ty::Is(ty) | Ty::Free(ty) => render_type(ty),
                Ty::Float => "f64".to_string(),
                _ => "i64".to_string(),
            };
            let cast = match (is_float(place), &found) {
                (true, Ty::Is(ty) | Ty::Free(ty)) if integer(ty).is_some() => {
                    format!("; write `(..) as {to}`")
                }
                _ => String::new(),
            };
            let what = match part {
                Part::Key => "key",
                Part::Value => "value",
                Part::Set => "set",
            };
            let text = format!(
                "`{method}` of a `{}` takes a {what} of type `{to}`, and this value has the \
                 type `{from}`{cast}",
                render_type(same)
            );
            self.report(text, arg.span(), TYPE_ERR_CODE);
        }
    }

    /// Report a float that a map gives in a place of an integer, and the other way: no
    /// conversion is written.
    fn other_read(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        let mut value = node;
        while let Node::Paren(inner, _) = value {
            value = inner;
        }
        let (Node::MethodCall { span, .. }, Ty::Is(ty) | Ty::Free(ty)) = (value, found) else {
            return false;
        };
        if !self
            .small_reads
            .iter()
            .any(|(at, of)| at == span && of == ty)
        {
            return false;
        }
        let differs = is_float(ty) && integer(want.ty).is_some()
            || integer(ty).is_some() && is_float(want.ty);
        if differs {
            let (at, to) = (want.place, render_type(want.ty));
            let text = format!(
                "{at} of type `{to}` cannot hold this value of type `{}`: write `(..) as {to}`",
                render_type(ty)
            );
            self.report(text, node.span(), TYPE_ERR_CODE);
        }
        differs
    }

    /// Do the set and the map of the types `a` and `b` stand for each other? A set is stored as a map
    /// that holds 1 for each element, so they need one key type, and the map holds numbers.
    fn stand_for_each_other(&self, a: &TypeAnn, b: &TypeAnn) -> bool {
        let numbers = |parts: &[TypeAnn]| match parts {
            [_, value] => self.class(value) == Some(Class::Number),
            _ => true,
        };
        keyed(a).zip(keyed(b)).is_some_and(|((_, a), (_, b))| {
            one_name(&a[0]) == one_name(&b[0]) && numbers(a) && numbers(b)
        })
    }

    /// Report a map or a set in a place of a map or a set with other parts, or a map with float
    /// values in a place of the record `Map` or of `map` alone, whose reads give words.
    pub(super) fn other_map(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        if self.number_place(node, found, want) || self.other_read(node, found, want) {
            return true;
        }
        let Ty::Is(ty) = found else {
            return false;
        };
        let Some((kind, parts)) = keyed(ty) else {
            return false;
        };
        let place = match want.ty {
            TypeAnn::Ref { target, .. } => target,
            place => place,
        };
        let words = matches!(place, TypeAnn::Named(name)
            if matches!(name.rsplit('.').next(), Some("Map" | "map")));
        let float = kind == "map" && is_float(&parts[1]);
        let differs = keyed(place).is_some_and(|(of, _)| match of == kind {
            true => self.other_class(place, found),
            false => !self.stand_for_each_other(place, ty),
        });
        if !(differs || words && float) {
            return false;
        }
        let text = format!(
            "{} of type `{}` cannot hold this value of type `{}`: a {kind} keeps the types of its \
             parts",
            want.place,
            render_type(want.ty),
            render_type(ty)
        );
        self.report(text, node.span(), TYPE_ERR_CODE);
        true
    }
}

fn kind_of(ty: &TypeAnn) -> &'static str {
    match ty {
        TypeAnn::Generic { name, .. } if name == "set" => "set",
        _ => "map",
    }
}
