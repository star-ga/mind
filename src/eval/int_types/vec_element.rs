// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of what a `Vec`, a map or a set gives back through `std.vec` and `std.map`.
//!
//! `vec_get`, `map_get` and the other reads are declared to give an `i64`, `vec_push` a `Vec` and
//! `map_insert` a `Map` without type arguments. A `u64` or `usize` element, key or value is stored
//! as a `u64` word, so that is its type. Every other one keeps the declared result until release
//! 0.11: an `i64` holds it, and `u8 + u8` of two elements does not start to wrap. A name without
//! written type arguments that gets a collection of each kind has none.

use super::ty::{Int, Ty, int_of, is_float, merge, through_ref};
use super::{Declared, Engine, Typer};
use crate::ast::{Node, Span, TypeAnn};
use crate::eval::lower::map_methods;
use crate::eval::string_record::std_method;

/// `vec`, `map` or `set` for a value, or a borrow of one, that is a collection.
pub(super) fn collection_kind(owner: &Ty) -> Option<&'static str> {
    collection(owner).map(|(kind, _)| kind)
}

/// The same with the name of the type as it is written.
fn collection(owner: &Ty) -> Option<(&'static str, &str)> {
    let Ty::Is(of) = owner else {
        return None;
    };
    let of = match of {
        TypeAnn::Ref { target, .. } => target,
        of => of,
    };
    let TypeAnn::Generic { name, .. } = of else {
        return None;
    };
    let kind = match name.as_str() {
        "Vec" | "array" => "vec",
        "map" => "map",
        "set" => "set",
        _ => return None,
    };
    Some((kind, name))
}

/// The name of the type `of`, when it is a name alone.
fn named(of: &TypeAnn) -> Option<&str> {
    match of {
        TypeAnn::Named(name) => Some(name),
        _ => None,
    }
}

/// The record that holds a collection of the kind `kind`.
fn record(kind: &str) -> &'static str {
    match kind {
        "map" | "set" => "Map",
        _ => "Vec",
    }
}

/// The list type that grows of `ty`, as the `let` that builds one writes it.
pub(super) fn grown(ty: &TypeAnn) -> Option<TypeAnn> {
    match ty {
        TypeAnn::Generic { name, args } if matches!(name.as_str(), "array" | "Vec") => {
            Some(TypeAnn::Generic {
                name: "array".to_string(),
                args: args.clone(),
            })
        }
        TypeAnn::Ref { target, .. } => grown(target),
        _ => None,
    }
}

pub(super) fn grown_value(ty: &Ty) -> Option<TypeAnn> {
    match ty {
        Ty::Is(ty) => grown(ty),
        _ => None,
    }
}

/// The number of arguments of a method that the language has itself.
fn language_arguments(prefix: &str, method: &str) -> Option<usize> {
    match (prefix, method) {
        ("vec", "len" | "length") => Some(0),
        ("vec", "get" | "push") => Some(1),
        ("vec", "set") => Some(2),
        _ => map_methods::method(prefix, method).map(|found| found.takes.len()),
    }
}

impl Typer<'_> {
    /// The integer type `of`, when an `i64` does not hold it, and from release 0.11 on when an
    /// `i64` calculates in another way.
    fn own_part(&self, of: &TypeAnn) -> Option<TypeAnn> {
        let of = self.decls.resolve(of);
        match int_of(&of)? {
            Int::U64 => Some(TypeAnn::Named("u64".to_string())),
            Int::Narrow(_) | Int::Half(_) => self.mixed.types.by_release(None, Some(of)),
            Int::Wide => None,
        }
    }

    /// The name and the written type arguments of a `Vec` or an `array` (a `Vec` handle), a map or
    /// a set, or of a borrow of one, where one argument is an integer type of its own.
    fn wide<'t>(&self, ty: &'t TypeAnn) -> Option<(&'t str, &'t [TypeAnn])> {
        match ty {
            TypeAnn::Ref { target, .. } => self.wide(target),
            TypeAnn::Generic { name, args }
                if matches!(name.as_str(), "Vec" | "array" | "map" | "set")
                    && args.iter().any(|of| self.own_part(of).is_some()) =>
            {
                Some((name, args))
            }
            _ => None,
        }
    }

    /// The type of the call `callee` of `found` where it says more than the declared result.
    pub(super) fn vec_call(&self, callee: &str, found: &Declared, types: &[Ty]) -> Option<Ty> {
        let Some(collection @ Ty::Is(of)) = types.first() else {
            return None;
        };
        let (kind, args) = self.wide(of)?;
        let keyed = matches!(kind, "map" | "set");
        // The resolved declaration decides: a function of the program may have the same name.
        if found.owner.as_deref() != Some(if keyed { "std.map" } else { "std.vec" }) {
            return None;
        }
        // A read gives the type argument `at`: the element of a `Vec` or a set, or a key or a value.
        let at = match (callee.rsplit(['.', ':']).next()?, keyed) {
            ("vec_get", false) | ("map_key_at", true) => 0,
            ("map_get" | "map_get_str" | "map_value_at", true) if kind == "map" => 1,
            ("vec_push", false) | ("map_insert" | "map_insert_str", true) => {
                return Some(collection.clone());
            }
            _ => return None,
        };
        args.get(at).and_then(|of| self.own_part(of)).map(Ty::Is)
    }

    /// The number of arguments of a method of a `Vec`, an `array`, a map or a set, where it is
    /// known. A method that the language has itself is lowered as such; another one is the
    /// function `vec_<name>` or `map_<name>` without its receiver.
    pub(super) fn method_arguments(&self, owner: &Ty, method: &str) -> Option<usize> {
        let (prefix, name) = collection(owner)?;
        language_arguments(prefix, method).or_else(|| {
            if prefix == "set" {
                return None;
            }
            let std = self.of_std(name);
            let found = self.decls.method(&format!("{prefix}_{method}"), std)?;
            found.params.len().checked_sub(1)
        })
    }

    /// The function of std that `method` of a text, or of a `Vec` or `Map` without a written
    /// element type, means, with its number of arguments, where the function of the program takes
    /// the value.
    fn std_arguments(&self, owner: &Ty, method: &str) -> Option<(String, Option<usize>)> {
        let of = match owner {
            Ty::Is(TypeAnn::Ref { target, .. }) => target,
            Ty::Is(of) => of,
            _ => return None,
        };
        let TypeAnn::Named(name) = of else {
            return None;
        };
        let own = |name: &str| !self.of_std(name);
        let function = std_method::meant(name, method, own)?;
        let found = self.decls.method(&function, false)?;
        let params = found.params.iter().map(|param| self.decls.resolve(param));
        if !std_method::takes(name, &params.collect::<Vec<_>>()) {
            return None;
        }
        // The runtime has some of them alone (`split`, `trim`): their number is known too.
        let count = std_method::count(&function)?;
        Some((function, count.checked_sub(1)))
    }

    /// The method of an `impl` of the program that `method` of a text, a list or a map means: it
    /// stands before the one of std.
    fn impl_method(&self, owner: &Ty, method: &str) -> Option<String> {
        let (name, method) = match (collection(owner), owner) {
            // `Vec<T>` is the list `array<T>` here, and the name `Vec` alone is the record.
            (Some((_, "Vec")), _) => ("array", method),
            (Some((_, name)), _) => (name, method),
            (_, owner) if method == "byte" => return self.own_byte(owner.clone().or_i64()),
            (_, Ty::Is(TypeAnn::Ref { target, .. })) => (named(target)?, method),
            (_, Ty::Is(of)) => (named(of)?, method),
            _ => return None,
        };
        let method = match (name, method) {
            ("array" | "map" | "set", "length") => "len",
            _ => method,
        };
        let function = match collection(owner) {
            Some(_) => std_method::of_collection(name, method)?,
            None => std_method::meant(name, method, |name: &str| !self.of_std(name))?,
        };
        (self.decls.of_impl(&function) && !std_method::stays(name, method)).then_some(function)
    }

    /// The function of the program that `x.byte()` means: it goes before the low byte of a number.
    fn own_byte(&self, owner: Ty) -> Option<String> {
        let Ty::Is(of) = through_ref(owner) else {
            return None;
        };
        // `usize` is another name of `u64`.
        let names = match crate::doc::render_type(&of) {
            of if of == "u64" => vec![of, "usize".to_string()],
            of => vec![of.trim_start_matches('&').to_string()],
        };
        let bare = |name: &str| name.rsplit('.').next().unwrap_or(name).to_lowercase();
        names.into_iter().find_map(|name| {
            let function = format!("{}_byte", bare(&name));
            let found = self.decls.method(&function, false)?;
            let first = self.decls.resolve(found.params.first()?);
            let first = match first {
                TypeAnn::Ref { target, .. } => *target,
                first => first,
            };
            let takes = first == of || bare(&crate::doc::render_type(&first)) == bare(&name);
            // A plain function with such a name is a method of a record or an enum alone.
            let number = int_of(&of).is_some() || is_float(&of) || of == TypeAnn::ScalarBool;
            (takes && (!number || self.engine != Engine::Lowering || self.decls.of_impl(&function)))
                .then_some(function)
        })
    }

    /// The function `vec_<name>`, `map_<name>` or `set_<name>` of the program that a method call
    /// with `given` arguments means: the method of the language with that name takes another
    /// number, so only the function can be meant. A method that changes the collection is left:
    /// its statement stores a result back.
    pub(super) fn own_method(&self, owner: &Ty, method: &str, given: usize) -> Option<String> {
        if let Some(function) = method.strip_prefix('#') {
            return Some(function.to_string());
        }
        if let Some(function) = self.impl_method(owner, method) {
            return Some(function);
        }
        if matches!(method, "push" | "set" | "insert" | "add") {
            return None;
        }
        let of_language = collection_kind(owner).map(|prefix| {
            let name = if method == "length" { "len" } else { method };
            (
                format!("{prefix}_{name}"),
                language_arguments(prefix, method),
            )
        });
        let (function, takes) = of_language.or_else(|| self.std_arguments(owner, method))?;
        if takes? == given {
            return None;
        }
        let found = self.decls.method(&function, false)?;
        (found.params.len() == given + 1).then_some(function)
    }

    /// A method of such a collection. `push` gives the same `Vec` back, and a method that the
    /// language does not have itself is the function `vec_<name>` of a plain `Vec`. A method of a
    /// map or a set that is a function `map_<name>` is that function of a plain `Map`.
    pub(super) fn vec_method(&self, owner: &mut Ty, method: &str) -> Option<Ty> {
        let Ty::Is(of) = owner else {
            return None;
        };
        let (kind, args) = self.wide(of)?;
        let std = self.of_std(kind);
        if matches!(kind, "map" | "set") {
            let function = format!("map_{method}");
            let found = self.decls.method(&function, std)?;
            let text = args.first().map(|key| self.decls.resolve(key));
            let text = matches!(text, Some(TypeAnn::Named(name)) if name == "string");
            // `mindc test` has no method of a map with string keys: the call by the address of
            // a key would be another read than the one of a build.
            if text && found.owner.as_deref() == Some("std.map") {
                return self.vec_call(&function, &found, std::slice::from_ref(owner));
            }
            *owner = Ty::Is(TypeAnn::Named("Map".to_string()));
            return None;
        }
        // A function `vec_push` of the program says itself what `v.push(x)` gives.
        let same =
            |found: Declared| matches!(found.ret, Some(TypeAnn::Named(name)) if name == "Vec");
        match method {
            "push" if self.decls.method("vec_push", std).is_none_or(same) => {
                return Some(owner.clone());
            }
            "push" | "get" | "last" | "pop" | "clone" | "len" | "length" => {}
            _ => *owner = Ty::Is(TypeAnn::Named("Vec".to_string())),
        }
        None
    }

    /// Is `value` a new `Vec` or map of std, which has no element yet?
    fn new_vec(&self, value: &Node) -> bool {
        let Node::Call { callee, args, span } = value else {
            return false;
        };
        let owner = match callee.rsplit(['.', ':']).next() {
            Some("vec_new") => "std.vec",
            Some("map_new") => "std.map",
            _ => return false,
        };
        let found = self.decls.callee(callee, *span);
        args.is_empty() && found.is_some_and(|found| found.owner.as_deref() == Some(owner))
    }

    /// Does each way of `value` give a new `Vec` or map, which has no element yet?
    pub(super) fn empty(&self, value: &Node) -> bool {
        let last = |stmts: &[Node]| stmts.last().is_some_and(|last| self.empty(last));
        match value {
            Node::Paren(inner, _) => self.empty(inner),
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch) && last(other),
            _ => self.new_vec(value),
        }
    }

    /// `value`, the type of the ways that have elements, joined with `empty`, that of the ways that
    /// give a new `Vec`: such a way says nothing about an unsigned element.
    pub(super) fn with_empty(&self, value: Ty, empty: Option<Ty>) -> Ty {
        let wide = matches!(&value, Ty::Is(of) if self.wide(of).is_some());
        match empty {
            Some(empty) if !wide => merge(value, empty),
            _ => value,
        }
    }

    /// The type of the name of a `let` without a written element, and the mark of one that a
    /// later value may give the element. A name that also gets a `Vec` of another element has
    /// none: its elements keep the declared result in each place.
    pub(super) fn vec_start(&self, at: Span, value: &Node, ty: Ty) -> (Ty, Option<Span>) {
        let wide = match &ty {
            Ty::Is(of) => self.wide(of).map(|(kind, _)| record(kind)),
            _ => None,
        };
        if wide.is_none() && !self.new_vec(value) {
            return (ty, None);
        }
        match (self.plain.contains(&at), wide) {
            (true, Some(plain)) => (Ty::Is(TypeAnn::Named(plain.to_string())), None),
            (true, None) => (ty, None),
            (false, _) => {
                let widened = self.widened.get(&at);
                (widened.map_or(ty, |of| Ty::Is(of.clone())), Some(at))
            }
        }
    }

    /// The name of the `let` at `at`, of the type `place`, gets `value` of the type `ty`.
    pub(super) fn vec_taken(
        &mut self,
        at: Span,
        name: &str,
        place: &TypeAnn,
        value: &Node,
        ty: &Ty,
    ) {
        if matches!(ty, Ty::Is(of) if self.wide(of).is_some()) {
            let kept = self.vec_kept(place.clone(), ty);
            // The lines before this one, in a loop, read the same elements: type them again.
            let later = self.wide(place).is_none() && !self.plain.contains(&at);
            if later && self.widened.insert(at, kept.clone()).is_none() {
                self.again = true;
            }
            self.mark(name, |bound| bound.ty = Ty::Is(kept));
        } else if !self.new_vec(value) && self.plain.insert(at) {
            self.again = true;
        }
    }

    /// The type of a name that is declared as `place` and gets a value of the type `ty`: a `Vec`
    /// or a `Map` without written type arguments has those of its value.
    pub(super) fn vec_kept(&self, place: TypeAnn, ty: &Ty) -> TypeAnn {
        match (place, ty) {
            (TypeAnn::Named(name), Ty::Is(of))
                if self.wide(of).is_some_and(|(kind, _)| name == record(kind)) =>
            {
                of.clone()
            }
            (place, _) => place,
        }
    }
}
