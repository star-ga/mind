// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Payload facts of the built-in `Option` / `Result`.
//!
//! The prelude enums are generic, so their registered payload type (`T`)
//! says nothing. Their payload facts come from the declared type instead
//! (`Option<string>`: the `Some` payload is a string) and from the value a
//! constructor is given (`Some("abc")`), so a payload bound by a `match` arm
//! is typed, and a string payload stored where an integer is declared is a
//! recorded store like any other.

use std::collections::BTreeSet;

use super::facts::{Decls, Env, Fact};
use super::kinds::Family;
use crate::ast::{Literal, Module, Node, Span};
use crate::eval::callees::Callees;

/// A variant of the built-in `Option` / `Result` prelude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Variant {
    /// `Some(v)`: the payload is the first part of [`Fact::Sum`].
    Some,
    /// `Ok(v)`: the payload is the first part too.
    Ok,
    /// `Err(e)`: the payload is the second part.
    Err,
    /// `None`: no payload.
    None,
}

impl Variant {
    /// The fact of this variant built with a payload of fact `value`.
    pub(super) fn build(self, value: Fact) -> Fact {
        match self {
            Variant::Some => Fact::sum(value, Fact::Never, Family::Option),
            Variant::Ok => Fact::sum(value, Fact::Never, Family::Result),
            Variant::Err => Fact::sum(Fact::Never, value, Family::Result),
            Variant::None => Fact::sum(Fact::Never, Fact::Never, Family::Option),
        }
    }

    /// The fact of this variant's payload in a value with fact `fact`;
    /// `None` when `fact` is not a sum.
    pub(super) fn payload_of(self, fact: &Fact) -> Option<Fact> {
        let part = match (self, fact) {
            (Variant::Some | Variant::Ok, Fact::Sum(ok, ..)) => (**ok).clone(),
            (Variant::Err, Fact::Sum(_, err, _)) => (**err).clone(),
            // A payload of a value that may hold a string, or whose type is
            // not known, is no better known.
            (_, Fact::MaybeStr | Fact::Any | Fact::Unknown) => fact.clone(),
            _ => return None,
        };
        // A payload the sum never holds: the arm is unreachable.
        Some(if part == Fact::Never {
            Fact::Unknown
        } else {
            part
        })
    }
}

impl Decls {
    /// The built-in variant `path` names, unless a module enum of that name
    /// (or, for a bare name, a module variant of that name) shadows it.
    pub(super) fn builtin_variant(&self, path: &str) -> Option<Variant> {
        let (owner, variant) = match path.rsplit_once("::") {
            Some((head, variant)) => (Some(head.rsplit('.').next().unwrap_or(head)), variant),
            None => (None, path),
        };
        let which = match (owner, variant) {
            (None | Some("Option"), "Some") => Variant::Some,
            (None | Some("Result"), "Ok") => Variant::Ok,
            (None | Some("Result"), "Err") => Variant::Err,
            (None | Some("Option"), "None") => Variant::None,
            _ => return None,
        };
        let shadowed = match owner {
            Some(owner) => self.local_enum(owner),
            None => self.local_variant(variant),
        };
        (!shadowed).then_some(which)
    }

    /// The built-in variant of a bare `Some`, `Ok` or `Err` that an enum of the program has as a
    /// variant too. A call of it builds the built-in value, for the check refuses it at each
    /// other place (`int_types::built_in_sums`).
    pub(super) fn beside_variant(&self, name: &str) -> Option<Variant> {
        let which = match name {
            "Some" => Variant::Some,
            "Ok" => Variant::Ok,
            "Err" => Variant::Err,
            _ => return None,
        };
        let replaced = self.local_enum("Option") || self.local_enum("Result");
        (!replaced && self.local_variant(name)).then_some(which)
    }

    /// The constructor names that a call reads as a function, by the rule of the lowering
    /// ([`Callees::names`]). The table is built only when a function of such a name exists.
    pub(super) fn sum_fns(&self, module: &Module) -> BTreeSet<&'static str> {
        let mut found: BTreeSet<_> = ["Some", "Ok", "Err"].into();
        found.retain(|name| self.params.contains_key(*name) || self.project_fn(name).is_some());
        if !found.is_empty() {
            let table = Callees::of_module(module, &self.aliases);
            found.retain(|name| table.names(name, Span::new(0, 0)));
        }
        found
    }

    /// The fact of `value` where the type `to` is written.
    pub(super) fn value_for(&self, to: &Fact, value: &Node, env: &Env) -> Fact {
        self.wanted_variant(to, value, env)
            .or_else(|| self.new_collection(to, value, env))
            .unwrap_or_else(|| self.value_fact(value, env))
    }

    /// `array<T>.new()`, `set<T>.new()` and `map<K, V>.new()` hold the written type `to`. One file
    /// under `mindc test` has no table of the records of std, so the call has no type of its own.
    pub(super) fn new_collection(&self, to: &Fact, value: &Node, env: &Env) -> Option<Fact> {
        let Node::Call { callee, args, .. } = value else {
            return None;
        };
        let fits = match (to, callee.as_str()) {
            (Fact::Elems(of, _), "vec_new" | "map_new") => **of != Fact::Never,
            (Fact::Map(..), "map_new") => true,
            _ => false,
        };
        if !fits || !args.is_empty() {
            return None;
        }
        let made = match self.value_fact(value, env) {
            Fact::Any | Fact::Unknown => self.is_opaque(callee, env),
            // `new` of a type `vec` of the program is no `new` of a list: the place says which.
            Fact::Record(name) => callee.strip_suffix("_new") == name.rsplit(['.', ':']).next(),
            _ => false,
        };
        made.then(|| to.clone())
    }

    /// Where the written type wants the variant, a call of its name builds it, also beside a
    /// function or a variant of that name. A bare `None` or `Ok` is a variant of the wanted enum of
    /// the program, where that one has the name too.
    pub(super) fn wanted_variant(&self, to: &Fact, value: &Node, env: &Env) -> Option<Fact> {
        if let (Fact::Enum(of, _), Node::Lit(Literal::Ident(name), _)) = (to, value) {
            let bare = matches!(name.as_str(), "None" | "Some" | "Ok" | "Err");
            let own = bare && !env.contains_key(name);
            let mut variants = self.numbers_of(&of.name).filter(|_| own)?.into_iter();
            return variants.any(|(of, ..)| of == *name).then(|| to.clone());
        }
        let (Fact::Sum(..), Node::Call { callee, args, .. }) = (to, value) else {
            return None;
        };
        let beside = self.beside_variant(callee);
        if beside.is_none() && !self.variant_fns.contains(callee.as_str()) {
            return None;
        }
        let first = args
            .first()
            .map_or(Fact::Never, |a| self.value_fact(a, env));
        Some(
            beside
                .or_else(|| self.builtin_variant(callee))?
                .build(first),
        )
    }

    /// The values of a bare `Ok(..)` at the place of an enum of the program that has the variant.
    pub(super) fn place_payload(&self, to: &Fact, value: &Node, env: &Env) {
        let (of, callee, args) = match (to, value) {
            (Fact::Boxed(of), Node::Call { callee, args, .. }) => (of, callee, args),
            (Fact::Elems(of, _) | Fact::Vec(of), Node::ArrayLit { elements, .. }) => {
                return elements
                    .iter()
                    .for_each(|node| self.place_payload(of, node, env));
            }
            _ => return,
        };
        if callee.contains("::") || self.builtin_variant(callee).is_none() {
            return;
        }
        let payload = self.variant_payload(&format!("{of}::{callee}"));
        for (ty, arg) in payload.iter().flat_map(|found| &found.types).zip(args) {
            let fact = self.value_fact(arg, env);
            self.place(&self.typed_fact(ty), &fact, arg, env);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::eval::string_equality::analyze_interpreted;

    /// How many comparisons `mindc test` refuses where the list `v` begins as `value`.
    fn refused(decls: &str, ty: &str, value: &str) -> usize {
        let src = format!(
            "{decls}\nfn p() -> i64 {{\n    let mut v: {ty} = {value};\n    \
             if v[0] != v[1] {{ return 0; }}\n    return 1;\n}}"
        );
        let module = crate::parser::parse(&src).expect("parses");
        analyze_interpreted(&module).refused.len()
    }

    #[test]
    fn a_new_collection_keeps_the_written_type() {
        for (ty, value) in [
            ("array<string>", "array<string>.new()"),
            ("array<i64>", "array<i64>.new()"),
            ("map<i64, string>", "map<i64, string>.new()"),
        ] {
            assert_eq!(refused("", ty, value), 0, "{ty}");
            // A value of no known type may hold a string at each place.
            assert_ne!(refused("", ty, "made()"), 0, "{ty}");
        }
        // The function of the program with that name says itself what it gives.
        let own = "fn vec_new() -> array<i64> { return [1, 2]; }";
        assert_ne!(refused(own, "array<string>", "array<string>.new()"), 0);
        assert_ne!(refused("", "map<i64, string>", "array<string>.new()"), 0);
    }
}
