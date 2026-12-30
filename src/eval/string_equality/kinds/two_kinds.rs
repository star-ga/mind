// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a value that is a float on one way and an integer on another one.
//!
//! The branches of an `if`, the arms of a `match` and the assignments of a variable give one value,
//! and it has one type. A float beside an integer handed on its bits, a text beside a number its
//! address. Two integer types of which none holds the other one, as `i64` and `u64`, change only the
//! numbers that one of them does not hold: a warning. Only a value that is read is judged, and only
//! kinds that are known: a `bool` beside 0 or 1, and a text beside the null 0, stay.

mod kind;

use std::collections::BTreeSet;
use std::rc::Rc;

use super::super::RefusedKind;
use super::super::addresses::held;
use super::super::borders::refused;
use super::super::facts::{Bound, Decls, Env, Fact, site};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::int_types::above_i64;
use crate::type_checker::nerve_walk::for_each_child;
use kind::{Kind, Meeting, Reader, Way, is_written};

/// How the text of the refusal starts, after "expected ".
const ONE: &str = "one type on each way that gives this value";
const HELP: &str = "write one type: `2.0` beside a float, or a cast, as `n as f64`, `x as i64` or \
                    `u as i64`; for a variable write it at its `let`, as `let mut x = 1.0;`";

/// The one switch: `true` turns the warning for two kinds that the build makes one into the refusal of
/// release 0.11.
const TWO_KINDS_ARE_REFUSED: bool = false;

/// The help for a refusal of this file that says `what`.
pub(in super::super) fn help(what: &str) -> Option<&'static str> {
    let own = what.starts_with(ONE).then_some(HELP);
    own.or_else(|| super::number_class::help(what))
}

/// Is this a float or a `bool`, which no enum takes as the number of a variant?
pub(in super::super) fn is_no_integer(fact: &Fact) -> bool {
    matches!(Kind::of(fact), Some(Kind::Float | Kind::Truth))
}

/// Can this be the number of a variant?
pub(in super::super) fn is_integer(fact: &Fact) -> bool {
    fact.is_number() && !is_no_integer(fact)
}

/// Why the part with this number and the second fact does not fit where the first one is declared.
type Misfit<'a> = dyn Fn(usize, &Fact, &Fact) -> Option<(String, bool)> + 'a;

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
    let judge = |(at, (a, b)): (usize, (&Fact, &Fact))| part(at, a, b).or_else(|| kinds(a, b));
    // An address in an integer is a warning only, so it hides no other part.
    let address = |(_, (_, b)): &(usize, (&Fact, &Fact))| held(b).is_some();
    let pairs = || declared.iter().zip(facts).enumerate();
    let other = pairs().filter(|pair| !address(pair)).find_map(judge);
    other.or_else(|| pairs().find_map(judge))
}

fn payload_key(name: &str) -> String {
    format!("@payload {name}")
}

fn list_key(name: &str) -> String {
    format!("@floats {name}")
}

/// Has the binding of `name` that `env` holds the mark `key`? A later binding of the name stands at
/// another place.
fn is_marked(key: &str, name: &str, env: &Env) -> bool {
    let mark = env.get(key);
    mark.is_some_and(|of| env.get(name).is_some_and(|bound| bound.site == of.site))
}

/// Mark `name`, which a pattern binds to the payload of an `Option` or a `Result`: the build makes
/// such a value a float where it stands beside one.
pub(in super::super) fn note_payload(env: &mut Env, name: &str) {
    if let Some(bound) = env.get(name).cloned() {
        Rc::make_mut(env).insert(payload_key(name), bound);
    }
}

/// Is `list` the name of a list of floats that grows? No build stores a float in one, so each number
/// that is read out of it is a whole one. A slice and a fixed array can hold a fraction.
fn holds_whole(list: &Node, env: &Env) -> bool {
    match list {
        Node::Paren(inner, _) => holds_whole(inner, env),
        Node::Lit(Literal::Ident(name), _) => is_marked(&list_key(name), name, env),
        _ => false,
    }
}

/// Does `node` read a number out of such a list?
fn reads_whole(node: &Node, env: &Env) -> bool {
    match node {
        Node::Paren(inner, _) => reads_whole(inner, env),
        Node::IndexAccess { receiver, .. } => holds_whole(receiver, env),
        Node::MethodCall {
            receiver, method, ..
        } => matches!(method.as_str(), "get" | "last" | "pop") && holds_whole(receiver, env),
        _ => false,
    }
}

/// Is `node` such a payload, by its name or by a method like `unwrap`, or a whole number of a list of
/// floats?
fn is_payload(decls: &Decls, node: &Node, env: &Env) -> bool {
    match node {
        Node::Lit(Literal::Ident(name), _) => is_marked(&payload_key(name), name, env),
        Node::MethodCall { receiver, .. } => {
            matches!(decls.value_fact(receiver, env), Fact::Sum(..)) || reads_whole(node, env)
        }
        Node::IndexAccess { .. } => reads_whole(node, env),
        Node::Try { .. } => true,
        _ => false,
    }
}

/// Is `node` an `if` or a `match`?
fn is_branch(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_branch(inner),
        node => matches!(node, Node::If { .. } | Node::Match { .. }),
    }
}

/// What the check has seen of the numbers that stand beside a float.
#[derive(Default)]
pub(in super::super) struct BesideFloats {
    /// The values of a branch or a `match` in the place of a float.
    places: BTreeSet<(usize, usize)>,
    /// The value, the number in it, and the warning.
    numbers: Vec<(Span, Span, String)>,
}

/// The warning `what` about a form that a later release refuses.
fn said_later(what: &str) -> (RefusedKind, String) {
    let kind = RefusedKind::Said(crate::diagnostics::VALUE_CHANGE_CODE);
    (kind, format!("{what}; from 0.11 on this is refused"))
}

impl Decls {
    /// Mark `name`, which is bound next: a list of floats that grows by its type `ann`, or a name that
    /// keeps a number of such a list, the value of its `let` or a row of `list`.
    pub(in super::super) fn note_whole(
        &self,
        env: &mut Env,
        name: &String,
        ann: Option<&TypeAnn>,
        (value, list): (Option<&Node>, Option<&Node>),
    ) {
        let grows = |ty: &TypeAnn| {
            let named =
                matches!(self.resolve(ty), TypeAnn::Generic { name, .. } if name == "array");
            named
                && matches!(self.fact_in(ty, env), Fact::Elems(of, _) if Kind::of(&of) == Some(Kind::Float))
        };
        let key = if ann.is_some_and(grows) {
            list_key(name)
        } else if value.is_some_and(|value| reads_whole(value, env))
            || list.is_some_and(|list| holds_whole(list, env))
        {
            payload_key(name)
        } else {
            return;
        };
        let bound = Bound {
            fact: Fact::Any,
            site: Some((site(name), ann.is_some())),
            shape: None,
        };
        Rc::make_mut(env).insert(key, bound);
    }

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
        let whole = ways.iter().flat_map(Way::kinds).all(Kind::is_whole);
        if whole && Kind::of(&bound.fact) == Some(Kind::Float) {
            return;
        }
        if Kind::of(&bound.fact) == Some(Kind::Float) {
            self.note_float_place(value);
            // The numbers on the ways of a branch are judged beside its floats (`read_in`).
            if is_branch(value) {
                ways.retain(|way| !way.kinds().all(Kind::is_whole));
            }
        }
        ways.insert(0, Way::of(&bound.fact, value.span()));
        self.judge(&ways, Reader::Typed, value.span());
    }

    fn read_in(&self, node: &Node, env: &Env, read: bool, at: Reader) {
        if read && matches!(node, Node::If { .. } | Node::Match { .. }) {
            let mut ways = Vec::new();
            self.ways(node, env, &mut ways);
            self.judge(&ways, at, node.span());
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
                let constant = self.constant(node, env);
                way.sign = constant.map(|n| n >= 0);
                way.written = is_written(node);
                // The build writes a constant and a name that never changes as its number.
                let named = matches!(node, Node::Lit(Literal::Ident(_), _));
                let small = |kind| matches!(kind, Kind::Integer(name) if name != "i64");
                let zero = constant == Some(0) && !way.kinds().any(small);
                way.zero = zero && (way.written || named);
                if self.is_answer(node, env) {
                    way.is(Kind::Answer);
                } else if self.writes_bits(node) {
                    way.is(Kind::Written(None));
                } else if above_i64(node) {
                    way.is(Kind::Above);
                } else if matches!(node, Node::Lit(Literal::Ident(_), _))
                    && way.kinds().any(|kind| kind == Kind::Written(None))
                {
                    way.is(Kind::Constant);
                }
                out.push(way);
            }
        }
    }

    /// Judge the `ways` of the value at `whole`.
    fn judge(&self, ways: &[Way], reader: Reader, whole: Span) {
        let first = |how: Meeting| {
            ways.iter().enumerate().find_map(|(at, way)| {
                let mut before = ways[..at].iter();
                let (kind, other) = before.find_map(|other| way.meeting(other, reader, how))?;
                Some((kind.name(), other.name(), way.at))
            })
        };
        let text =
            |kind: &str, other: &str| format!("{ONE}, and this one gives {kind}, beside {other}");
        let until = |kind: &str, other: &str| {
            format!("this way gives {kind}, beside {other} on another one")
        };
        let later = first(Meeting::Later);
        let refused_now = later.clone().filter(|_| TWO_KINDS_ARE_REFUSED);
        let float = first(Meeting::InFloat);
        let never = first(Meeting::Never).or(refused_now);
        if let (None, Some((kind, other, span))) = (&never, &float) {
            let one = (whole, *span, until(kind, other));
            self.beside_floats.borrow_mut().numbers.push(one);
        }
        if let Some((kind, other, span)) = never.or(float) {
            self.misplace(Some((text(&kind, &other), false)), span);
        } else if let Some((kind, other, span)) = first(Meeting::Signs) {
            self.report(refused(
                RefusedKind::ReadAs(false),
                span,
                text(&kind, &other),
            ));
        } else if let Some((kind, other, span)) = later.or_else(|| first(Meeting::Truth)) {
            self.later(&until(&kind, &other), span);
        }
    }

    /// `value` stands in the place of a float: a whole number that is written on a way of it is that float.
    pub(super) fn note_float_place(&self, value: &Node) {
        match value {
            Node::Paren(inner, _) => self.note_float_place(inner),
            Node::If { span, .. } | Node::Match { span, .. } | Node::Block { span, .. } => {
                let mut found = self.beside_floats.borrow_mut();
                found.places.insert((span.start(), span.end()));
            }
            _ => {}
        }
    }

    /// Each place of the function is known: the numbers whose place is a float have a warning until 0.11.
    pub(in super::super) fn settle_floats(&self) {
        let BesideFloats { places, numbers } = self.beside_floats.take();
        for (whole, at, text) in numbers {
            let known = places.contains(&(whole.start(), whole.end())) && !TWO_KINDS_ARE_REFUSED;
            let mut all = self.misplaced.borrow_mut();
            let found = all.get_mut(&(at.start(), at.end()));
            // Another rule may have refused the value at this place.
            if let Some(found) = found.filter(|found| known && found.what.starts_with(ONE)) {
                (found.kind, found.what) = said_later(&text);
            }
        }
    }

    /// A form that a later release refuses: warn, and build it as before.
    pub(in super::super) fn later(&self, what: &str, span: Span) {
        let (kind, text) = said_later(what);
        self.report(refused(kind, span, text));
    }

    /// A value `what` at a place of another type that 0.10.8 read rightly: this release warns, and
    /// release 0.11 refuses it.
    pub(in super::super) fn right_today(&self, what: &str, span: Span) {
        let (text, code) = crate::diagnostics::judged(false, format!("expected {what}"), "E2001");
        self.report(refused(RefusedKind::Said(code), span, text));
    }
}
