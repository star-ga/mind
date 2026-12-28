// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a pattern binds, a `print` of such a name, and a pattern of a type that the value does
//! not have.

use crate::ast::{Literal, MatchArm, Node, Pattern, Span};

use super::borders::{named, plain, refused};
use super::facts::{Decls, Env, Fact, Payload, Units, tuple_parts};
use super::kinds::{By, Num, two_kinds::note_payload};
use super::parts::{Shape, is_unit, text};
use super::slots::is_record;
use super::{PRINT_TEXT, RefusedKind};

/// Rewrite a `print` operand that the walk decided. A string goes to `PRINT_TEXT`. An `i64` goes
/// into parentheses at its own position: no source text has that, every engine reads it as the
/// value itself, and `io_calls` reads it as the proof of the type.
pub(super) fn mark_operand(arg: &mut Node, number: bool) {
    let span = arg.span();
    let value = std::mem::replace(arg, Node::Lit(Literal::Int(0), span));
    *arg = if number {
        Node::Paren(Box::new(value), span)
    } else {
        Node::Call {
            callee: PRINT_TEXT.to_string(),
            args: vec![value],
            span,
        }
    };
}

/// How a message names a value of a known type: [`named`], a text or a number. `None` for one that
/// can be the address of a value of another type.
pub(super) fn value_name(fact: &Fact) -> Option<String> {
    let known =
        fact.by() < By::Kept && !is_unit(fact) && !matches!(fact.num(), Num::Open | Num::Address);
    named(fact).or_else(|| match fact {
        Fact::Str(_) => Some("a text".to_string()),
        fact if fact.is_number() && known => Some("a number".to_string()),
        _ => None,
    })
}

/// Why the literal `pattern` is no value of the type that `fact` says; `truth`: it is `true` or
/// `false`, which the tree gives as 1 and 0.
fn no_literal_of(pattern: &Pattern, truth: bool, fact: &Fact) -> Option<(String, bool)> {
    if !matches!(pattern, Pattern::Literal(Literal::Int(_))) || !fact.by().is_own() {
        return None;
    }
    let text = match (truth, fact.num()) {
        (true, Num::Float | Num::Is("f32" | "f64")) => {
            "a pattern for a float, and this is a `bool`: write a guard, as `x if x > 0.0 => ..`"
        }
        (false, Num::Is("bool")) => {
            "a pattern for a `bool`, and this is a number: write `true` or `false`"
        }
        (true, Num::Is(name)) if name != "bool" => {
            "a pattern for an integer, and this is a `bool`: write the number, or compare the \
             value first, as `match n != 0 { true => .., false => .. }`"
        }
        _ => return None,
    };
    Some((text.to_string(), truth))
}

/// Has a `match` with these arms one for every other value?
fn takes_the_rest(arms: &[MatchArm]) -> bool {
    let rest = |a: &MatchArm| matches!(a.pattern, Pattern::Wildcard | Pattern::Ident(_));
    arms.iter().any(|a| a.guard.is_none() && rest(a))
}

/// Is `declared` an own enum with the name of a built-in sum, and `fact` that sum?
fn is_own_sum(declared: &Fact, fact: &Fact) -> bool {
    let bare = |name: &str| matches!(name.rsplit(['.', ':']).next(), Some("Option" | "Result"));
    matches!((declared, fact), (Fact::Boxed(name), Fact::Sum(..)) if bare(name))
}

impl Decls {
    /// Can the integer `of` with `fact` be the address of a value, as `vec_get` gives one? A constant,
    /// a calculation and a name with a written number type are numbers.
    fn may_be_address(&self, of: &Node, fact: &Fact, env: &Env) -> bool {
        let written = match of {
            Node::Lit(Literal::Ident(name), _) => env.get(name).and_then(|bound| bound.site),
            _ => None,
        };
        let number = written.is_some_and(|(_, declared)| declared)
            || super::borders::is_operator(of)
            || self.constant(of, env).is_some();
        fact.is_number() && fact.num().is_wide() && !number
    }

    /// Why the built-in variant `path` is no value of the type that `fact` says. An own enum can
    /// have a variant of that name, and an integer of 64 bits that a list gave can be an address.
    fn no_sum(&self, path: &str, fact: &Fact) -> Option<(String, bool)> {
        self.builtin_variant(path)?;
        let own = match fact {
            Fact::Sum(..) => true,
            Fact::Boxed(owner) => self.variant_payload(&format!("{owner}::{path}")).is_some(),
            _ => false,
        };
        let name = value_name(fact).filter(|_| !own)?;
        let text =
            format!("a pattern for {name}, and `{path}` is one of an `Option` or a `Result`");
        Some((text, false))
    }

    /// The target for the `print` operand `arg`, numbered `ordinal`, when it is a name whose value
    /// in `env` is an `i64` by a declared type or a literal. The result of a function that
    /// declares none does not count.
    pub(super) fn i64_mark(
        &self,
        ordinal: usize,
        arg: &Node,
        env: &Env,
    ) -> Option<(usize, Option<Shape>)> {
        let Node::Lit(Literal::Ident(_), _) = arg else {
            return None;
        };
        let fact = self.value_fact(arg, env);
        let number = fact.by().is_own() && fact.num() == Num::Is("i64");
        number.then_some((ordinal, Some(Shape::Number("i64"))))
    }

    /// Bind every name `pattern` introduces, matched against a value with
    /// `fact`: a variant payload binding gets the payload's declared type.
    pub(super) fn bind_pattern(&self, pattern: &Pattern, fact: Fact, env: &mut Env) {
        let says = fact.is_read_back().then(|| fact.clone());
        let mut pending = vec![(pattern, fact, false)];
        while let Some((pattern, fact, held)) = pending.pop() {
            match pattern {
                Pattern::Ident(name) => {
                    self.bind_site(env, name, fact, false, says.clone());
                    if held {
                        note_payload(env, name);
                    }
                }
                _ => {
                    let held = matches!(fact, Fact::Sum(..));
                    let parts = self.parts(pattern, &fact).into_iter();
                    pending.extend(parts.map(|(part, fact)| (part, fact, held)));
                }
            }
        }
    }

    /// The patterns inside of `pattern`, each with the fact of its part of a value with `fact`.
    fn parts<'p>(&self, pattern: &'p Pattern, fact: &Fact) -> Vec<(&'p Pattern, Fact)> {
        match pattern {
            Pattern::Tuple(args) => {
                let parts = tuple_parts(fact.clone(), args.len());
                args.iter().zip(parts).collect()
            }
            Pattern::EnumVariant { path, args } => {
                // A built-in `Option` / `Result` payload has the scrutinee's
                // payload fact; the prelude's registered payload type is
                // generic and proves nothing about it.
                // On an `Option` or a `Result`, a bare name beside a variant is the built-in.
                let sum = matches!(fact, Fact::Sum(..));
                let beside = || self.beside_variant(path).filter(|_| sum);
                if let Some(variant) = self.builtin_variant(path).or_else(beside) {
                    let fact = variant.payload_of(fact).unwrap_or(Fact::Unknown);
                    return args.iter().map(|arg| (arg, fact.clone())).collect();
                }
                let payload = self.pattern_payload(path, fact);
                let of = |i| payload.as_ref().map(|p| self.payload_fact(p, i));
                let parts = args.iter().enumerate();
                parts
                    .map(|(i, arg)| (arg, of(i).unwrap_or(Fact::Unknown)))
                    .collect()
            }
            Pattern::EnumStruct { path, fields } => {
                let payload = self.pattern_payload(path, fact);
                let of = |field: &String| {
                    if self.knows_struct(path) {
                        return self.declared_field_fact(path, field);
                    }
                    let payload = payload.as_ref()?;
                    let index = payload.names.iter().position(|n| n == field)?;
                    Some(self.payload_fact(payload, index))
                };
                let parts = fields.iter();
                parts
                    .map(|(field, arg)| (arg, of(field).unwrap_or(Fact::Unknown)))
                    .collect()
            }
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => Vec::new(),
        }
    }

    /// The payload of the variant `path` in a pattern for a value with `fact`: a variant without
    /// its enum is one of the enum of the value.
    fn pattern_payload(&self, path: &str, fact: &Fact) -> Option<Payload> {
        match fact {
            Fact::Boxed(owner) if !path.contains("::") => {
                self.variant_payload(&format!("{owner}::{path}"))
            }
            _ => None,
        }
        .or_else(|| self.variant_payload(path))
    }

    /// Record a value with `fact` that `span` takes apart into more `names` than it has parts: the
    /// last ones have no slot. Fewer names read their own parts. `type_checker::one_tuple` judges
    /// `(T,)`.
    pub(super) fn count_names(&self, fact: &Fact, names: usize, span: Span) {
        let Fact::Tuple(parts, _) = fact else {
            // A number, a text, a record and an enum have no parts to take: a name got a piece of
            // memory behind an address.
            let known = !matches!(fact.num(), Num::Open | Num::NoValue(_) | Num::Address);
            let whole = fact.is_number() && known
                || matches!(
                    fact,
                    Fact::Str(_) | Fact::Record(_) | Fact::Boxed(_) | Fact::Enum(..)
                )
                || matches!(fact, Fact::Sum(..));
            let text = format!("a tuple of {names} parts, and this is {}", text(fact));
            return self.misplace(whole.then_some((text, false)), span);
        };
        if parts.len() > 1 && names > parts.len() {
            let kind = RefusedKind::Names(names, parts.len());
            self.report(refused(kind, span, String::new()));
        }
    }

    /// Record each enum variant and each number in `pattern` that stands for a value of another
    /// type than `of`, which has `fact`. A pattern has no span: the one of `of` stands for it.
    pub(super) fn check_pattern(
        &self,
        (arm, arms): (&MatchArm, &[MatchArm]),
        fact: Fact,
        of: &Node,
        env: &Env,
    ) {
        let (pattern, span) = (&arm.pattern, of.span());
        let written = self.bools.range((arm.span.start(), 0)..).next();
        let truth = written.is_some_and(|(at, _)| *at == arm.span.start());
        match no_literal_of(pattern, truth, &fact) {
            // Without an arm for the rest, a `true` on a number leaves values without one.
            Some((text, true)) if !takes_the_rest(arms) => {
                self.misplace(Some((text, false)), arm.span);
            }
            Some((text, _)) => self.later(&text, arm.span),
            None => {}
        }
        let open = self.may_be_address(of, &fact, env);
        let mut pending = vec![(pattern, fact, open)];
        while let Some((pattern, fact, open)) = pending.pop() {
            let parts = self.parts(pattern, &fact).into_iter();
            pending.extend(parts.map(|(part, fact)| (part, fact, false)));
            if let Pattern::Tuple(args) = pattern {
                self.count_names(&fact, args.len(), span);
            }
            let declared = match pattern {
                Pattern::EnumVariant { path, .. }
                | Pattern::EnumStruct { path, .. }
                | Pattern::Literal(Literal::Ident(path))
                    if path.contains("::") && self.builtin_variant(path).is_none() =>
                {
                    self.variant_fact(path)
                }
                Pattern::Literal(Literal::Int(_)) => Some(Fact::NUMBER),
                Pattern::EnumVariant { path, .. } if !open => {
                    self.misplace(self.no_sum(path, &fact), span);
                    None
                }
                _ => None,
            };
            let address = |of: &Fact| open && matches!(of, Fact::Record(_) | Fact::Boxed(_));
            let judged = |of: &Fact| !address(of) && !is_own_sum(of, &fact);
            if let Some(declared) = declared.filter(judged) {
                let fact = self.as_number(&declared, &fact, of, env).unwrap_or(fact);
                if !self.takes_number(pattern, &declared, &fact) {
                    self.pattern_place(&declared, &fact, span);
                }
            }
        }
    }

    /// Record a pattern of `declared` for a value with `fact`. Two enums of one name in two modules
    /// have other tags, so an arm of the other one never matches: it is no wrong value.
    pub(super) fn pattern_place(&self, declared: &Fact, fact: &Fact, span: Span) {
        let found = match (declared, fact) {
            (
                Fact::Record(a) | Fact::Boxed(a) | Fact::Enum(Units { name: a, .. }, _),
                Fact::Record(b) | Fact::Boxed(b) | Fact::Enum(Units { name: b, .. }, _),
            ) if a.rsplit('.').next() == b.rsplit('.').next() => None,
            // An arm of the enum that the value has not is not taken.
            (Fact::Enum(..), Fact::Enums) => None,
            // Nor is one that a number has not.
            (Fact::Enum(..), other) if other.is_number() && plain(declared).is_some() => None,
            (Fact::Enum(..), Fact::Str(_)) => value_name(fact),
            (Fact::Record(_) | Fact::Boxed(_), other)
                if !is_record(other) || matches!(other, Fact::Sum(..)) =>
            {
                value_name(other)
            }
            (
                Fact::Record(_) | Fact::Boxed(_),
                Fact::Record(_) | Fact::Boxed(_) | Fact::Enum(..),
            ) if declared != fact => named(fact),
            (Fact::Enum(a, _), Fact::Enum(b, _)) if a != b => named(fact),
            _ => return self.misplace(self.misfit(declared, fact, None, None), span),
        };
        let texts = named(declared).zip(found);
        let text = texts.map(|(a, b)| (format!("a value of {a}, and this is {b}"), false));
        self.misplace(text, span);
    }
}
