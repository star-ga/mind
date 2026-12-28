// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a value that is a float on one way and an integer on another one.
//!
//! The branches of an `if`, the arms of a `match` and the assignments of a variable give one value,
//! and it has one type. A float beside an integer handed on its bits, a text beside a number its
//! address. An `i64` beside a `u64` loses its sign above the largest `i64` only: a warning. Only a
//! value that is read is judged, and only kinds that are known: a `bool` beside 0 or 1, and a text
//! beside the null 0, stay.

use std::rc::Rc;

use super::super::RefusedKind;
use super::super::borders::refused;
use super::super::facts::{Decls, Env, Fact};
use super::Num;
use crate::ast::{Literal, Node, Span};
use crate::type_checker::nerve_walk::for_each_child;

/// How the text of the refusal starts, after "expected ".
const ONE: &str = "one type on each way that gives this value";
const HELP: &str = "write one type: `2.0` beside a float, or a cast, as `n as f64`, `x as i64` or \
                    `u as i64`; for a variable write it at its `let`, as `let mut x = 1.0;`";

/// The help for a refusal of this file that says `what`.
pub(in super::super) fn help(what: &str) -> Option<&'static str> {
    let own = what.starts_with(ONE).then_some(HELP);
    own.or_else(|| super::number_class::help(what))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    Text,
    Truth,
    /// A literal: its value, when it is known.
    Written(Option<i64>),
    Signed,
    /// 64 bits without a sign.
    Unsigned,
    Integer,
}

/// One end of a value: what it is, its place, and for a constant whether it is 0 or more.
type Way = (Fact, Span, Option<bool>);

/// [`Way`] in short: the kind, and what the constant is.
type Way1 = (Kind, Option<bool>);

/// Who reads the value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// A `let` without a type: the value alone says the type of the name.
    Name,
    /// A written type says what the ways become.
    Typed,
    Other,
}

impl Kind {
    fn of(fact: &Fact) -> Option<Kind> {
        if !fact.by().is_own() {
            return None;
        }
        Some(match (fact, fact.num()) {
            (Fact::Str(_), _) => Kind::Text,
            (_, Num::Float | Num::Is("f32" | "f64")) => Kind::Float,
            (_, Num::Is("bool")) => Kind::Truth,
            (_, Num::Literal(low, high)) => Kind::Written((low == high).then_some(low)),
            (_, Num::Is("i64" | "isize")) => Kind::Signed,
            (_, Num::Is("u64" | "usize")) => Kind::Unsigned,
            (_, Num::Is("i8" | "i16" | "i32" | "u8" | "u16" | "u32")) => Kind::Integer,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Kind::Float => "a float",
            Kind::Text => "a text",
            Kind::Truth => "a `bool`",
            Kind::Signed => "an `i64`",
            Kind::Unsigned => "a `u64`",
            Kind::Written(_) | Kind::Integer => "an integer",
        }
    }

    /// Can one value have both kinds, where `at` reads it?
    fn meets(self, other: Kind, at: Reader) -> bool {
        let one_way = |a: Kind, b: Kind| match (a, b) {
            (Kind::Float, b) => b == Kind::Float,
            (Kind::Text, b) => matches!(b, Kind::Text | Kind::Written(Some(0))),
            (Kind::Truth, Kind::Written(Some(0 | 1))) => true,
            (Kind::Truth, b) => at != Reader::Name || b == Kind::Truth,
            (Kind::Signed, Kind::Unsigned) => at == Reader::Typed,
            _ => true,
        };
        one_way(self, other) && one_way(other, self)
    }
}

/// Is this a float or a `bool`, which no enum takes as the number of a variant?
pub(in super::super) fn is_no_integer(fact: &Fact) -> bool {
    matches!(Kind::of(fact), Some(Kind::Float | Kind::Truth))
}

/// Can this be the number of a variant?
pub(in super::super) fn is_integer(fact: &Fact) -> bool {
    fact.is_number() && !is_no_integer(fact)
}

/// Why a value with the second fact does not fit where the first one is declared.
type Misfit<'a> = dyn Fn(&Fact, &Fact) -> Option<(String, bool)> + 'a;

/// A part of a tuple with `facts` that does not fit where `declared` is declared: `part`
/// finds a value of another type, and here is a float where an integer stands, or the reverse.
pub(in super::super) fn in_tuple(
    declared: &[Fact],
    facts: &[Fact],
    part: &Misfit,
) -> Option<(String, bool)> {
    let float = |kind: Kind| kind == Kind::Float;
    let kinds = |a: &Fact, b: &Fact| {
        let (want, have) = (Kind::of(a)?, Kind::of(b)?);
        let mixed = float(want) != float(have) && ![want, have].contains(&Kind::Text);
        let (want, have) = (want.name(), have.name());
        let text = format!("{want} in this part, and this is {have}: write a cast, as `x as i64`");
        mixed.then_some((text, false))
    };
    let judge = |(a, b): &(&Fact, &Fact)| part(a, b).or_else(|| kinds(a, b));
    // An address in an integer is a warning only, so it hides no other part.
    let address = |(_, b): &(&Fact, &Fact)| super::super::addresses::held(b).is_some();
    let mut others = declared.iter().zip(facts).filter(|pair| !address(pair));
    let other = others.find_map(|pair| judge(&pair));
    other.or_else(|| declared.iter().zip(facts).find_map(|pair| judge(&pair)))
}

fn payload_key(name: &str) -> String {
    format!("@payload {name}")
}

/// Mark `name`, which a pattern binds to the payload of an `Option` or a `Result`: the build makes
/// such a value a float where it stands beside one.
pub(in super::super) fn note_payload(env: &mut Env, name: &str) {
    if let Some(bound) = env.get(name).cloned() {
        Rc::make_mut(env).insert(payload_key(name), bound);
    }
}

/// Is `node` such a payload, by its name or by a method like `unwrap`?
fn is_payload(decls: &Decls, node: &Node, env: &Env) -> bool {
    match node {
        // A later binding of the name stands at another place.
        Node::Lit(Literal::Ident(name), _) => env
            .get(&payload_key(name))
            .is_some_and(|of| env.get(name).is_some_and(|bound| bound.site == of.site)),
        Node::MethodCall { receiver, .. } => {
            matches!(decls.value_fact(receiver, env), Fact::Sum(..))
        }
        Node::Try { .. } => true,
        _ => false,
    }
}

impl Decls {
    /// Judge each value that the statement `node` reads. The lists in it are statements of their own.
    pub(in super::super) fn one_type(&self, node: &Node, env: &Env) {
        self.read_in(node, env, false, Reader::Other);
        let Node::Assign { name, value, .. } = node else {
            return;
        };
        // The class check judges a variable with a written type.
        let bound = env.get(name).filter(|b| matches!(b.site, Some((_, false))));
        let Some(bound) = bound else { return };
        let mut ways = Vec::new();
        self.ways(value, env, &mut ways);
        // An integer that is stored in a float variable becomes that float.
        let whole = |(fact, ..): &Way| is_integer(fact);
        if Kind::of(&bound.fact) == Some(Kind::Float) && ways.iter().all(whole) {
            return;
        }
        ways.insert(0, (bound.fact.clone(), value.span(), None));
        self.judge(&ways, Reader::Typed);
    }

    fn read_in(&self, node: &Node, env: &Env, read: bool, at: Reader) {
        if read && matches!(node, Node::If { .. } | Node::Match { .. }) {
            let mut ways = Vec::new();
            self.ways(node, env, &mut ways);
            self.judge(&ways, at);
        }
        match node {
            Node::Paren(inner, _) => self.read_in(inner, env, read, at),
            Node::If { cond, .. } | Node::While { cond, .. } => {
                self.read_in(cond, env, true, Reader::Other);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.read_in(scrutinee, env, true, Reader::Other);
                let fact = self.value_fact(scrutinee, env);
                for arm in arms {
                    let mut env = env.clone();
                    self.bind_pattern(&arm.pattern, fact.clone(), &mut env);
                    if !matches!(arm.body, Node::Block { .. }) {
                        self.read_in(&arm.body, &env, false, Reader::Other);
                    }
                }
            }
            Node::For { start, end, .. } => {
                self.read_in(start, env, true, Reader::Other);
                self.read_in(end, env, true, Reader::Other);
            }
            Node::ForEach { collection, .. } => self.read_in(collection, env, true, Reader::Other),
            Node::Block { .. } | Node::Region { .. } => {}
            Node::FnDef(..) | Node::Closure(..) => {}
            _ => {
                let at = match node {
                    Node::Let { ann, .. } if ann.is_none() => Reader::Name,
                    Node::Let { .. } => Reader::Typed,
                    _ => Reader::Other,
                };
                for_each_child(node, &mut |child| self.read_in(child, env, true, at));
            }
        }
    }

    /// Each end of `node` that gives its value, with the place.
    fn ways(&self, node: &Node, env: &Env, out: &mut Vec<Way>) {
        let list = |stmts: &[Node], out: &mut Vec<Way>| {
            let Some((last, init)) = stmts.split_last() else {
                return;
            };
            if let Some(env) = self.scope_after(init, env, 0) {
                self.ways(last, &env, out);
            }
        };
        match node {
            Node::Paren(inner, _) => self.ways(inner, env, out),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => list(stmts, out),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => {
                list(then_branch, out);
                list(other, out);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let fact = self.value_fact(scrutinee, env);
                for arm in arms {
                    let mut env = env.clone();
                    self.bind_pattern(&arm.pattern, fact.clone(), &mut env);
                    self.ways(&arm.body, &env, out);
                }
            }
            _ if is_payload(self, node, env) => {}
            _ => {
                let fixed = self.constant(node, env).map(|n| n >= 0);
                out.push((self.value_fact(node, env), node.span(), fixed));
            }
        }
    }

    fn judge(&self, ways: &[Way], reader: Reader) {
        let kinds = ways
            .iter()
            .filter_map(|(fact, at, fixed)| Some((Kind::of(fact)?, at, *fixed)));
        let kinds: Vec<_> = kinds.collect();
        // `spare`: an `i64` constant of 0 or more beside a `u64` is no clash.
        let clash = |reader: Reader, spare: bool| {
            let fits = |a: Way1, b: Way1| {
                let pair =
                    |a: Way1, b: Kind| a == (Kind::Signed, Some(true)) && b == Kind::Unsigned;
                spare && (pair(a, b.0) || pair(b, a.0))
            };
            kinds
                .iter()
                .enumerate()
                .find_map(|(at, (kind, span, fixed))| {
                    let mut before = kinds[..at].iter();
                    let other = before.find(|(other, _, was)| {
                        !kind.meets(*other, reader) && !fits((*kind, *fixed), (*other, *was))
                    })?;
                    Some((*kind, other.0, **span))
                })
        };
        // A `bool` is 0 or 1 beside an integer on each way, so a `let` without a type gets a
        // warning only.
        let lenient = match reader {
            Reader::Name => Reader::Other,
            reader => reader,
        };
        if let Some((kind, other, span)) = clash(lenient, true) {
            let text = format!(
                "{ONE}, and this one gives {}, beside {}",
                kind.name(),
                other.name()
            );
            // Two names of two signs may be right, a constant below 0 as a `u64` is not.
            let signs = [Kind::Signed, Kind::Unsigned];
            let below = |way: &(Kind, &Span, Option<bool>)| way.2 == Some(false);
            let wrong = reader == Reader::Name && kinds.iter().any(below);
            if !wrong && signs.contains(&kind) && signs.contains(&other) {
                self.report(refused(RefusedKind::ReadAs(false), span, text));
            } else {
                self.misplace(Some((text, false)), span);
            }
        } else if let Some((kind, other, span)) = clash(reader, false) {
            let (kind, other) = (kind.name(), other.name());
            let text = format!("this way gives {kind}, beside {other} on another one");
            self.later(&text, span);
        }
    }

    /// A form that a later release refuses: warn, and build it as before.
    pub(in super::super) fn later(&self, what: &str, span: Span) {
        let text = format!("{what}; from 0.11 on this is refused");
        let kind = RefusedKind::Said(crate::diagnostics::VALUE_CHANGE_CODE);
        self.report(refused(kind, span, text));
    }
}
