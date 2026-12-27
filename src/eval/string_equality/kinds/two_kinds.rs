// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a value that is a float on one way and an integer on another one.
//!
//! The branches of an `if`, the arms of a `match` and the assignments of a variable give one value,
//! and it has one type. A float beside an integer handed on its bits, a text beside a number its
//! address, and an `i64` beside a `u64` or a `u32` beside an `i32` lost its sign. Only a value that is read is judged, and only
//! kinds that are known: a `bool` beside 0 or 1, and a text beside the null 0, stay.

use std::rc::Rc;

use super::super::facts::{Decls, Env, Fact};
use super::Num;
use crate::ast::{Literal, Node, Span};
use crate::eval::int_types::{above_i64, is_float};
use crate::type_checker::nerve_walk::for_each_child;

/// How the text of the refusal starts, after "expected ".
const ONE: &str = "one type on each way that gives this value";
const HELP: &str = "write one type: `2.0` beside a float, or a cast, as `n as f64`, `x as i64` or \
                    `u as i64`; for a variable write it at its `let`, as `let mut x = 1.0;`";

/// The help for a refusal of this file that says `what`.
pub(in super::super) fn help(what: &str) -> Option<&'static str> {
    what.starts_with(ONE).then_some(HELP)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    Text,
    Truth,
    /// A truth value that std gives as 1 or 0.
    Answer,
    /// A literal: its value, when it is known.
    Written(Option<i64>),
    /// A literal above the largest `i64`.
    Above,
    /// The type of an integer.
    Integer(&'static str),
}

/// Who reads the value.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    /// A `let` without a type: the value alone says the type of the name.
    Name,
    /// A written type says what the ways become.
    Typed,
    /// The same with a float type: a whole number that is written there is that float.
    Float,
    /// The place of a result, an argument or a field: it has a declared type.
    Placed,
    /// An element of an integer type: its own rule refuses a text there.
    Element,
    /// An operator, a condition or a `print` reads the value as it is.
    Other,
}

impl Reader {
    /// The reader of the values that stand in `node`.
    fn of(node: &Node) -> Reader {
        match node {
            Node::Let { ann: None, .. } => Reader::Name,
            Node::Let { ann: Some(ty), .. } if is_float(ty) => Reader::Float,
            Node::Let { .. } => Reader::Typed,
            Node::Return { .. }
            | Node::Call { .. }
            | Node::MethodCall { .. }
            | Node::StructLit { .. }
            | Node::FieldAssign { .. }
            | Node::Assign { .. }
            | Node::As { .. } => Reader::Placed,
            _ => Reader::Other,
        }
    }

    fn has_type(self) -> bool {
        matches!(self, Reader::Typed | Reader::Float | Reader::Placed)
    }
}

/// Is the integer type `name` signed, and how many bits has it?
fn shape(name: &str) -> (bool, u32) {
    let bits = name[1..].parse().unwrap_or(64);
    (name.starts_with('i'), bits)
}

/// Has a value with one of the two integer types a meaning where `at` reads it?
///
/// A type that holds each value of both is right for each reader. Of two others a name has no type.
/// Below 64 bits the build widens both, but not two of 32 bits. A `u64` beside a signed one is
/// read without a sign, unless its place has a type.
fn integers_meet(a: &str, b: &str, at: Reader) -> bool {
    let ((a, wide), (b, other)) = (shape(a), shape(b));
    let holds = a == b || if a { wide > other } else { other > wide };
    holds
        || match (wide.max(other), wide.min(other)) {
            _ if at == Reader::Name => false,
            (64, 64) => matches!(at, Reader::Typed | Reader::Float),
            (64, _) => at.has_type(),
            (32, 32) => false,
            _ => true,
        }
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
            (_, Num::Is(name)) if name.starts_with(['i', 'u']) => Kind::Integer(name),
            _ => return None,
        })
    }

    fn name(self) -> String {
        match self {
            Kind::Float => "a float".to_string(),
            Kind::Text => "a text".to_string(),
            Kind::Truth | Kind::Answer => "a `bool`".to_string(),
            Kind::Integer(name) if name.starts_with('u') => format!("a `{name}`"),
            Kind::Integer(name) => format!("an `{name}`"),
            Kind::Written(Some(n)) => format!("the number {n}"),
            Kind::Written(None) | Kind::Above => "an integer".to_string(),
        }
    }

    /// Can one value have both kinds, where `at` reads it?
    fn meets(self, other: Kind, at: Reader) -> bool {
        let one_way = |a: Kind, b: Kind| match (a, b) {
            (Kind::Float, Kind::Written(_) | Kind::Above) => at == Reader::Float,
            (Kind::Float, b) => b == Kind::Float,
            (Kind::Text, _) if at == Reader::Element => true,
            (Kind::Text, b) => matches!(b, Kind::Text | Kind::Written(Some(0))),
            (Kind::Truth, Kind::Written(Some(0 | 1)) | Kind::Answer) => true,
            (Kind::Truth, b) => at != Reader::Name || b == Kind::Truth,
            (Kind::Integer(a), Kind::Integer(b)) => integers_meet(a, b, at),
            (Kind::Integer(name), Kind::Written(Some(n))) => {
                let wide = at.has_type() || at != Reader::Name && shape(name).1 < 64;
                wide || Num::Is(name).holds(n, n)
            }
            (Kind::Integer(name), Kind::Above) => at.has_type() || shape(name) == (false, 64),
            _ => true,
        };
        one_way(self, other) && one_way(other, self)
    }
}

/// One end that gives the value.
struct Way {
    /// The kind of the value, or of each payload of a sum with its place.
    kinds: Vec<(usize, Kind)>,
    /// The payload of an `Option` or a `Result`: the build makes it a float beside one.
    payload: bool,
    at: Span,
}

impl Way {
    fn of(fact: &Fact, at: Span) -> Way {
        let parts = match fact {
            Fact::Sum(ok, err, _) => vec![(1, &**ok), (2, &**err)],
            Fact::Tuple(parts, _) => (3..).zip(parts).collect(),
            fact => vec![(0, fact)],
        };
        let kinds = parts.into_iter();
        let kinds = kinds.filter_map(|(part, fact)| Some((part, Kind::of(fact)?)));
        // Of the parts of a tuple only two integer types are judged here.
        let kinds = kinds.filter(|(part, kind)| *part < 3 || matches!(kind, Kind::Integer(_)));
        let (kinds, payload) = (kinds.collect(), false);
        Way { kinds, payload, at }
    }

    /// The kinds of this way and of `other` that no one value has.
    fn clash(&self, other: &Way, reader: Reader) -> Option<(Kind, Kind)> {
        let one = |(part, kind): &(usize, Kind)| {
            let (_, beside) = other.kinds.iter().find(|(at, _)| at == part)?;
            let float = [*kind, *beside].contains(&Kind::Float);
            let text = [*kind, *beside].contains(&Kind::Text);
            let made = float && !text && (*part > 0 || self.payload || other.payload);
            (!made && !kind.meets(*beside, reader)).then_some((*kind, *beside))
        };
        self.kinds.iter().find_map(one)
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

/// The first part of a tuple with `facts` that does not fit where `declared` is declared: `part`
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
    let mut pairs = declared.iter().zip(facts);
    pairs.find_map(|(a, b)| part(a, b).or_else(|| kinds(a, b)))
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
        let whole = |(_, kind): &(usize, Kind)| {
            matches!(kind, Kind::Written(_) | Kind::Above | Kind::Integer(_))
        };
        let mut kinds = ways.iter().flat_map(|way| &way.kinds);
        if Kind::of(&bound.fact) == Some(Kind::Float) && kinds.all(whole) {
            return;
        }
        ways.insert(0, Way::of(&bound.fact, value.span()));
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
                    Node::IndexAssign { receiver, .. } if self.holds_integers(receiver, env) => {
                        Reader::Element
                    }
                    node => Reader::of(node),
                };
                for_each_child(node, &mut |child| self.read_in(child, env, true, at));
            }
        }
    }

    /// Is `list` a list of integers?
    fn holds_integers(&self, list: &Node, env: &Env) -> bool {
        matches!(self.value_fact(list, env), Fact::Elems(of, _) if is_integer(&of))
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
            // On an `Option` the bare name is the variant, also in the arm that binds it.
            Node::Lit(Literal::Ident(name), _) if name == "None" => {}
            _ => {
                let mut way = Way::of(&self.value_fact(node, env), node.span());
                way.payload = is_payload(self, node, env);
                if self.is_answer(node, env) {
                    way.kinds = vec![(0, Kind::Answer)];
                } else if above_i64(node) {
                    way.kinds = vec![(0, Kind::Above)];
                }
                out.push(way);
            }
        }
    }

    fn judge(&self, ways: &[Way], reader: Reader) {
        let clash = ways.iter().enumerate().find_map(|(at, way)| {
            let mut before = ways[..at].iter();
            let (kind, other) = before.find_map(|other| way.clash(other, reader))?;
            Some((kind, other, way.at))
        });
        if let Some((kind, other, span)) = clash {
            let text = format!(
                "{ONE}, and this one gives {}, beside {}",
                kind.name(),
                other.name()
            );
            self.misplace(Some((text, false)), span);
        }
    }
}
