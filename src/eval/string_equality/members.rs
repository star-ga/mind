// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The fact of a method call, a field and a `?`.

use crate::ast::{Literal, Node, Param, TypeAnn};
use crate::eval::lower::map_methods::{self, Gives};
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;

use super::facts::{Decls, Env, Fact, join};
use super::kinds::{Aside, Num};
use super::parts::without_width;
use super::slots::holds_local;

/// Collection methods whose result is one element (a map's value).
const ELEMENT_METHODS: &[&str] = &["get", "get_str", "last", "pop"];

/// Collection methods whose result is a count, a flag, an address or the
/// status: never one element.
const SCALAR_COLLECTION_METHODS: &[&str] = &[
    "len",
    "length",
    "cap",
    "addr",
    "is_empty",
    "contains",
    "contains_key",
    "contains_key_str",
    "has",
    "set",
    "free",
];

/// Collection methods whose result is a count or a flag, never a handle:
/// the result of one on a parameter declared a collection, whatever a call
/// stores into it.
const COUNT_METHODS: &[&str] = &[
    "len",
    "length",
    "cap",
    "is_empty",
    "contains",
    "contains_key",
    "contains_key_str",
    "has",
];

/// Fields of the std `String` record, all `i64`.
const STRING_RECORD_FIELDS: &[&str] = &["addr", "len", "cap", "length"];

/// Does `method` store in a collection and give it?
pub(super) fn is_store(method: &str) -> bool {
    COLLECTION_MUTATORS.contains(&method)
}

impl Decls {
    pub(super) fn method_fact(
        &self,
        receiver: &Node,
        method: &str,
        args: &[Node],
        env: &Env,
        depth: usize,
    ) -> Fact {
        // Lowering resolves the method by the parameter's declared type, so a
        // value stored into the parameter that its type does not hold does
        // not change what a count or a flag of the collection is.
        if let Node::Lit(Literal::Ident(name), span) = receiver {
            let shape = self.local(name, *span, env).and_then(|b| b.shape.as_ref());
            if matches!(shape, Some(Fact::Elems(_, _) | Fact::Map(..)))
                && COUNT_METHODS.contains(&method)
                && shape.is_none_or(|of| self.impl_of_list(of, method).is_none())
            {
                return count(method);
            }
        }
        let receiver_fact = self.fact_at(receiver, env, depth);
        if let Some(own) = self.impl_of_list(&receiver_fact, method) {
            return self.call_fact(&own, &|| vec![receiver_fact.clone()], env);
        }
        if let Some(own) = self.own_of_other_number(&receiver_fact, method, args) {
            let given = || {
                let args = args.iter().map(|a| self.fact_at(a, env, depth));
                std::iter::once(receiver_fact.clone()).chain(args).collect()
            };
            return self.call_fact(&own, &given, env);
        }
        match &receiver_fact {
            Fact::Vec(_) if method == "length" => return count(method),
            Fact::Vec(element) if ELEMENT_METHODS.contains(&method) => {
                return self.contradicted.element((**element).clone());
            }
            // A tensor, whose methods give a number or a tensor.
            Fact::Elems(element, _) if **element == Fact::Never => return Fact::NUMBER,
            Fact::Map(..) if self.map_fact(&receiver_fact, method).is_some() => {
                let known = self.map_fact(&receiver_fact, method);
                return known.unwrap_or(Fact::Unknown);
            }
            // The methods that only a set has, and that give a set.
            Fact::Elems(..)
                if matches!(method, "union" | "intersection" | "difference")
                    && !self.own_of_map(method) =>
            {
                return receiver_fact;
            }
            Fact::Elems(element, _) | Fact::Map(element, _) if method != "clone" => {
                // The store of `v.push(1)` gives the collection itself.
                if is_store(method) {
                    return receiver_fact.clone();
                }
                return if ELEMENT_METHODS.contains(&method) {
                    self.contradicted.element((**element).clone())
                } else if SCALAR_COLLECTION_METHODS.contains(&method) {
                    // The handle of a collection that some call gives a string is one too.
                    match **element == Fact::MaybeStr && !COUNT_METHODS.contains(&method) {
                        true => Fact::MaybeStr,
                        false => count(method),
                    }
                } else {
                    Fact::Unknown
                };
            }
            Fact::Sum(ok, err, _) => match method {
                "unwrap" | "expect" => return (**ok).clone(),
                "unwrap_or" => {
                    let other = args.first().map(|a| self.fact_at(a, env, depth));
                    let other = other.unwrap_or(Fact::Unknown);
                    // A sum that says no payload has no width from its default either.
                    let other = match **ok == Fact::Never {
                        true => without_width(ok, other),
                        false => other,
                    };
                    return join((**ok).clone(), other);
                }
                "unwrap_err" => return (**err).clone(),
                "is_some" | "is_none" | "is_ok" | "is_err" => return count(method),
                _ => {}
            },
            // A zero-argument accessor named like a field reads it, without such a method.
            Fact::Record(owner)
                if args.is_empty() && !self.has_method_over_field(owner, method) =>
            {
                if let Some(fact) = self.declared_field_fact(owner, method) {
                    return fact;
                }
            }
            _ => {}
        }
        if let Some(fact) = self.std_method_fact(receiver, &receiver_fact, method, env) {
            return fact;
        }
        match self.method_callee(receiver, &receiver_fact, method, env) {
            Some(callee) if self.call_ret(&callee).is_some() => {
                let args = || {
                    let args = args.iter().map(|a| self.fact_at(a, env, depth));
                    // The name of a type is no argument.
                    let of_type = matches!(receiver_fact, Fact::Unknown | Fact::Any);
                    let first = (!of_type).then(|| receiver_fact.clone());
                    first.into_iter().chain(args).collect()
                };
                self.call_fact(&callee, &args, env)
            }
            // No function has this name: a copy has the type of the value.
            _ if method == "clone" => receiver_fact,
            None if receiver_fact.is_number() => {
                self.result_of_number(receiver, receiver_fact, method, env)
            }
            None if matches!(receiver_fact, Fact::MaybeStr | Fact::Any) => receiver_fact,
            // The runtime library supplies `trim`; the build refuses any other name.
            Some(_) if receiver_fact == Fact::STR && method == "trim" => Fact::STR,
            _ => Fact::Unknown,
        }
    }

    /// The fact for an immutable `let` (see [`Self::binding_fact`]).
    pub(super) fn let_fact(&self, ann: Option<&TypeAnn>, value: &Node, env: &Env) -> Fact {
        self.binding_fact(ann, value, env, 0).settled()
    }

    /// Note the type of `param`, a number of the fact `declared`, where the source writes it with
    /// another name: `usize` or an alias. Lowering finds a method on it by that name.
    pub(super) fn note_written(&self, param: &Param, declared: &Fact) {
        if let (TypeAnn::Named(ty), Num::Is(number)) = (&param.ty, declared.num()) {
            if ty != number {
                let at = super::facts::site(&param.name);
                self.written.borrow_mut().insert(at, owner_name(ty));
            }
        }
    }

    /// The functions that `method` of the number `receiver` with the fact `of` can mean. Of a value
    /// that is no parameter the name of the type is not known here, so each type with a method of
    /// that name counts.
    fn methods_of_number(
        &self,
        (receiver, of): (&Node, &Fact),
        method: &str,
        env: &Env,
    ) -> Vec<String> {
        let Num::Is(number) = of.num() else {
            return Vec::new();
        };
        let bound = match receiver {
            Node::Lit(Literal::Ident(name), _) => env.get(name).and_then(|bound| bound.site),
            _ => None,
        };
        let end = format!("_{method}");
        let mut found = Vec::new();
        if let Some((at, true)) = bound {
            let written = self.written.borrow().get(&at).cloned();
            found.push(written.unwrap_or_else(|| number.to_string()) + &end);
        } else {
            let one = format!("{number}{end}");
            found.extend(self.params.iter().filter_map(|(name, types)| {
                let TypeAnn::Named(ty) = types.as_ref()?.first()? else {
                    return None;
                };
                let own = name.strip_suffix(&end)? == owner_name(ty) && *name != one;
                own.then(|| name.clone())
            }));
            found.push(one);
        }
        found.retain(|name| {
            let own = || self.params.get(name).cloned().flatten();
            let types = own().or_else(|| self.opaque(name)).unwrap_or_default();
            let first = types.first().map(|ty| self.typed_fact(ty));
            first.is_some_and(|first| first.num() == of.num())
        });
        found
    }

    /// The one function that `method` of a number can mean (see [`Self::methods_of_number`]).
    pub(super) fn method_of_number(
        &self,
        number: (&Node, &Fact),
        method: &str,
        env: &Env,
    ) -> Option<String> {
        let mut found = self.methods_of_number(number, method, env);
        found.pop().filter(|_| found.is_empty())
    }

    /// The fact of `method` of the number `receiver` with the fact `of`, where no one function is
    /// meant: what all of them give, and the number itself where there is none.
    fn result_of_number(&self, receiver: &Node, of: Fact, method: &str, env: &Env) -> Fact {
        let given = || vec![of.clone()];
        let functions = self.methods_of_number((receiver, &of), method, env);
        let mut results = functions
            .iter()
            .map(|name| self.call_fact(name, &given, env));
        let Some(first) = results.next() else {
            return of;
        };
        match results.all(|other| other == first) {
            true => first,
            false => Fact::Unknown,
        }
    }

    /// Has the program a function that a later method `method` of a map or a set still means?
    fn own_of_map(&self, method: &str) -> bool {
        let names = map_methods::own_names("set", method);
        let added = |name: &String| map_methods::is_added(name);
        let own = |name: &String| self.call_ret(name).is_some();
        names.iter().any(|name| added(name) && own(name))
    }

    /// The fact of `method` of the map `of`, where it gives a value, a list or the map itself.
    fn map_fact(&self, of: &Fact, method: &str) -> Option<Fact> {
        let Fact::Map(value, Aside(key)) = of else {
            return None;
        };
        if self.own_of_map(method) {
            return None;
        }
        let list = |of: &Fact| Fact::Elems(Box::new(of.clone()), Aside(true));
        let found = map_methods::method("map", method)?;
        let value = || self.contradicted.element((**value).clone());
        match found.gives {
            Gives::Value => Some(value()),
            Gives::Keys => Some(list(key)),
            Gives::Values => Some(list(&value())),
            Gives::Same if found.added => Some(of.clone()),
            Gives::Same | Gives::Number => None,
        }
    }

    pub(super) fn field_fact(&self, receiver: &Node, field: &str, env: &Env, depth: usize) -> Fact {
        // `Enum.Variant` (a dotted variant access) is an enum value.
        if let Node::Lit(Literal::Ident(name), _) = receiver {
            if !env.contains_key(name) && self.knows_enum(name) {
                return self.enum_fact(name).unwrap_or(Fact::Unknown);
            }
        }
        match self.fact_at(receiver, env, depth) {
            Fact::Record(owner) => self
                .declared_field_fact(&owner, field)
                .unwrap_or(Fact::Unknown),
            Fact::Vec(_) if field == "length" => count(field),
            Fact::Vec(_) => (self.declared_field_fact("Vec", field)).unwrap_or(Fact::Unknown),
            Fact::Str(_) if STRING_RECORD_FIELDS.contains(&field) => count(field),
            Fact::Elems(_, _) | Fact::Map(..) if field == "length" || field == "len" => {
                count(field)
            }
            Fact::Tuple(facts, _) => field
                .parse::<usize>()
                .ok()
                .and_then(|i| facts.get(i).cloned())
                .unwrap_or(Fact::Unknown),
            fact @ (Fact::MaybeStr | Fact::Any) => fact,
            _ => Fact::Unknown,
        }
    }

    /// The fact of `inner?`: the payload of the `Result<T, E>` / `Option<T>`.
    pub(super) fn try_fact(&self, inner: &Node, env: &Env, depth: usize) -> Fact {
        let payload = match self.fact_at(inner, env, depth) {
            Fact::Sum(ok, ..) => *ok,
            _ => Fact::Unknown,
        };
        if payload != Fact::NUMBER {
            return payload;
        }
        let escaped = match inner {
            Node::Call { callee, .. } if !holds_local(env, callee) => {
                self.returns_escaped(callee, env)
            }
            Node::MethodCall {
                receiver, method, ..
            } => {
                let fact = self.fact_at(receiver, env, depth);
                match self.std_beside_own(receiver, &fact, method, env) {
                    Some(function) => self.std_returns_escaped(&function),
                    None => self
                        .method_callee(receiver, &fact, method, env)
                        .is_some_and(|c| self.returns_escaped(&c, env)),
                }
            }
            _ => false,
        };
        match escaped {
            true => Fact::MaybeStr,
            false => payload,
        }
    }
}

/// The name of the type `ty` in the name of a function that is a method of it.
fn owner_name(ty: &str) -> String {
    ty.rsplit('.').next().unwrap_or(ty).to_lowercase()
}

/// The number that the method or the field `name` of a value of the language gives.
fn count(name: &str) -> Fact {
    Fact::number(match name {
        "len" | "length" | "cap" | "addr" => Num::Is("i64"),
        "is_some" | "is_none" | "is_ok" | "is_err" => Num::Is("bool"),
        // The functions of std behind them give the number 1 or 0: a truth value too.
        "is_empty" | "contains" | "contains_key" | "contains_key_str" | "has" => Num::Literal(0, 1),
        _ => Num::Open,
    })
}
