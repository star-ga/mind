// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An integer that meets a variant of an enum with written numbers, `enum E { A = 10, B = 300 }`.
//!
//! A value of `E` runs as the place of its variant, and a cast gives the written number. A list or
//! a map of std keeps each element as an `i64`, so `vec_get(v, 0)` gives the place: it stands for
//! the variant in `==`, in `let e: E = ..` and in a pattern. Every other integer is a number, and
//! the pattern `E::B` on it is the pattern `300`. A build gets it written so here; the evaluator
//! compares by number itself (`enum_cmp::is_number_of`).
//!
//! Where the program keeps values of `E` as integers and nothing says what an integer is, the
//! pattern stays refused: a guess would take the wrong arm without a word.

use std::collections::BTreeMap;
use std::rc::Rc;

use super::borders::plain;
use super::facts::typed::Args;
use super::facts::{Bound, Decls, Env, Fact, Ret, Units, generic, is_vec};
use super::kinds::{By, Num};
use super::{children_mut, children_ref};
use crate::ast::{Literal, Module, Node, Pattern, TypeAnn};

/// The numbers that a build writes for the variants in patterns, by the address of the pattern.
pub(super) type Numbers = BTreeMap<usize, i64>;

/// The enum of `fact` when it has a written number that is not the place of its variant.
fn numbered(fact: &Fact) -> Option<&Units> {
    match fact {
        Fact::Enum(of, _) if plain(fact).is_none() => Some(of),
        _ => None,
    }
}

/// The key of `of` in [`super::slots::Contradicted::kept`]: other modules spell the enum with
/// another path.
fn key(of: &Units) -> &str {
    of.name.rsplit(['.', ':']).next().unwrap_or(&of.name)
}

/// The key of a value whose enum is not seen.
const UNSEEN: &str = "";

/// The key of what goes into the lists and maps whose type names no element.
const OPEN: &str = "[]";

/// The name of `callee` without its module.
fn tail(callee: &str) -> &str {
    callee.rsplit_once('.').map_or(callee, |(_, tail)| tail)
}

/// Does the function of std `callee` give an element of its first argument?
fn reads_element(callee: &str) -> bool {
    matches!(
        tail(callee),
        "vec_get" | "map_get" | "map_get_str" | "map_value_at"
    )
}

/// Gives the function of std `callee` a number of its list only? Every other one can hand the
/// list on.
pub(super) fn only_reads(callee: &str) -> bool {
    reads_element(callee) || tail(callee) == "map_key_at" || callee.ends_with("_len")
}

/// The key under which a scope marks that a call gives a type parameter of the function a number.
/// No name of a program has this form.
fn number_key() -> String {
    generic("number", "")
}

/// Mark in `env` that calls give a type parameter `others`, which is no record and no enum.
pub(super) fn note_number_given(env: &mut Env, others: Option<&Fact>) {
    if let Some(fact) = others.cloned() {
        let (site, shape) = (None, None);
        Rc::make_mut(env).insert(number_key(), Bound { fact, site, shape });
    }
}

/// Do calls give a type parameter of the function with `env` a number?
pub(super) fn gives_number(env: &Env) -> bool {
    let given = env.get(&number_key());
    given.is_some_and(|bound| bound.fact.is_number())
}

/// What the collection `fact` holds, where its type says so: its elements, or the keys of a map.
fn held(fact: &Fact, keys: bool) -> Option<&Fact> {
    match fact {
        Fact::Map(_, of) if keys => Some(&*of.0),
        Fact::Vec(of) | Fact::Elems(of, _) | Fact::Map(of, _) if !keys => Some(&**of),
        _ => None,
    }
    .filter(|of| !matches!(of, Fact::Unknown | Fact::Any))
}

impl Fact {
    /// Is it an integer that a function of std reads out of a list or a map?
    pub(super) fn is_read_back(&self) -> bool {
        self.is_number() && self.by() == By::Kept
    }
}

impl Decls {
    fn keep(&self, name: &str, number: bool) {
        // Each new mark costs one more walk, and only a pattern of such an enum asks for this one.
        if matches!(name, UNSEEN | OPEN) && !self.has_written_numbers() {
            return;
        }
        let kept = (name.to_string(), number);
        self.kept.borrow_mut().insert(kept);
    }

    /// Note a collection with `fact`: a function of std can read the places out of it, and out of
    /// each list made of it.
    pub(super) fn note_list(&self, fact: &Fact) {
        for of in [false, true].iter().filter_map(|keys| held(fact, *keys)) {
            match numbered(of) {
                Some(of) => self.keep(key(of), false),
                None => self.note_list(of),
            }
        }
    }

    /// Note a value with `fact` that a function of std or raw memory takes as an integer.
    pub(super) fn note_kept(&self, fact: &Fact) {
        match fact {
            Fact::Unknown | Fact::Any | Fact::Enums | Fact::Mixed => self.keep(UNSEEN, false),
            Fact::Sum(some, other, _) => [some, other].iter().for_each(|of| self.note_kept(of)),
            Fact::Tuple(parts, _) => parts.iter().for_each(|of| self.note_kept(of)),
            fact => {
                if let Some(of) = numbered(fact) {
                    self.keep(key(of), false);
                }
            }
        }
    }

    /// Note the value with `fact` that a function of std puts into `list`, where the type of the
    /// list names no element. A first 0 for a later store says nothing.
    pub(super) fn note_element(&self, list: &Fact, fact: &Fact) {
        if held(list, false).is_some() {
            return;
        }
        let first = matches!(fact.num(), Num::Literal(0, 0));
        match numbered(fact) {
            Some(_) => self.keep(OPEN, false),
            None if fact.is_number() && !fact.is_read_back() && !first => self.keep(OPEN, true),
            None => {}
        }
    }

    /// Note a list with `fact` that goes on at a place of type `declared`, which names no element.
    pub(super) fn note_open(&self, declared: &Fact, fact: &Fact) {
        if [false, true]
            .iter()
            .any(|keys| held(declared, *keys).is_some())
        {
            return;
        }
        for of in [false, true].iter().filter_map(|keys| held(fact, *keys)) {
            if of.is_number() || numbered(of).is_some() {
                self.keep(OPEN, of.is_number());
            }
        }
    }

    /// Do lists and maps whose type names no element get integers, and no variant? What is read
    /// out of one is no place then.
    fn open_lists_hold_numbers(&self) -> bool {
        self.keeps_as(OPEN, true) && !self.keeps_as(OPEN, false)
    }

    /// Note a read of raw memory: it can give the place that a record or a store keeps there.
    pub(super) fn note_load(&self, callee: &str) {
        if callee.starts_with("__mind_load_") {
            self.keep(UNSEEN, false);
        }
    }

    /// Note the cast of a value with `fact` to the type `to`: it gives the written number.
    pub(super) fn note_cast(&self, fact: &Fact, to: &Fact) {
        if let Some(of) = numbered(fact).filter(|_| to.is_number()) {
            self.keep(key(of), true);
        }
    }

    /// The fact of the number that `callee(args)` gives: a function of std may read an element.
    pub(super) fn read_back(&self, callee: &str, args: &Args, env: &Env, fact: Fact) -> Fact {
        let keys = tail(callee) == "map_key_at";
        let of_std = || self.is_opaque(callee, env) && self.project_fn(callee).is_none();
        // Without an enum with written numbers nothing asks for the mark.
        let mut kept = self.contradicted.kept.iter();
        let asked = kept.any(|(of, _)| !matches!(of.as_str(), UNSEEN | OPEN));
        if !(reads_element(callee) || keys) || !asked || !fact.is_number() || !of_std() {
            return fact;
        }
        match args().first().and_then(|of| held(of, keys)).map(numbered) {
            // The type of the list says that it holds something else.
            Some(None) => fact,
            None if self.open_lists_hold_numbers() => fact,
            _ => fact.marked(By::Kept),
        }
    }

    /// `fact` for the local binding at `site`: with another integer stored there it is no value out
    /// of a list any more.
    pub(super) fn unplaced(&self, site: usize, fact: Fact) -> Fact {
        match fact.is_read_back() && self.contradicted.mixed.contains(&site) {
            true => Fact::number(fact.num()),
            false => fact,
        }
    }

    fn keeps_as(&self, name: &str, number: bool) -> bool {
        let mut kept = self.contradicted.kept.iter();
        kept.any(|(of, is)| of == name && *is == number)
    }

    /// Is the integer with `fact` the place of a variant of the enum `of`, as a list gives it? A
    /// program that casts values of `of` too can keep both in lists, so it is refused.
    pub(super) fn is_place(&self, of: &Fact, fact: &Fact) -> bool {
        let Some(name) = numbered(of).filter(|_| fact.is_number()).map(key) else {
            return false;
        };
        fact.is_read_back() && self.keeps_as(name, false) && !self.keeps_as(name, true)
    }

    /// Does the program keep places of `of`, or values that are not seen, as integers?
    fn keeps_places(&self, of: &Units) -> bool {
        self.keeps_as(key(of), false) || self.keeps_as(UNSEEN, false)
    }

    /// The number by which `node` meets a variant of the enum `of`, where its fact, `fact`, alone
    /// does not say that it is one.
    pub(super) fn as_number(&self, of: &Fact, fact: &Fact, node: &Node, env: &Env) -> Option<Fact> {
        numbered(of)?;
        match fact {
            // One body for a number and for a variant.
            Fact::Any if env.contains_key(&number_key()) => Some(Fact::NUMBER),
            Fact::Enum(..) if fact.by() == By::Parameter => Some(Fact::NUMBER),
            // A place for an integer or for an enum that also gets a text.
            Fact::MaybeStr => {
                let says = self.declared(node, env).unwrap_or(Fact::NUMBER);
                says.is_number().then_some(says)
            }
            Fact::Unknown => self.declared(node, env).filter(Fact::is_number),
            _ => None,
        }
    }

    /// What a round of a `for` over `collection` gives where its type names no element: an integer,
    /// as `vec_get` reads it out of that list.
    pub(super) fn element_says(&self, collection: &Node, env: &Env) -> Option<Fact> {
        let list = self.value_fact(collection, env);
        let open = is_vec(&list) && held(&list, false).is_none();
        let read = open.then(|| self.typed_fact(&TypeAnn::ScalarI64))?;
        match self.open_lists_hold_numbers() {
            true => Some(read),
            false => Some(read.marked(By::Kept)),
        }
    }

    /// The number or the enum with written numbers that the `let` of a name says: by its type
    /// `ann`, or by the declaration of what `value` names.
    pub(super) fn let_says(&self, ann: Option<&TypeAnn>, value: &Node, env: &Env) -> Option<Fact> {
        let says = match ann {
            Some(ty) => Some(self.fact_in(ty, env)),
            None => self.declared(value, env),
        };
        says.filter(|fact| fact.is_number() || numbered(fact).is_some())
    }

    /// The type by which the parameter, the field or the function that `node` names is declared.
    fn declared(&self, node: &Node, env: &Env) -> Option<Fact> {
        match node {
            Node::Paren(inner, _) => self.declared(inner, env),
            Node::Lit(Literal::Ident(name), _) => env.get(name)?.shape.clone(),
            Node::FieldAccess {
                receiver, field, ..
            } => match self.fact_at(receiver, env, 0) {
                Fact::Record(owner) => self.written_field_fact(&owner, field),
                // A part of what a list gives as an integer.
                list => Some(list).filter(Fact::is_read_back),
            },
            Node::Call { callee, args, .. } => {
                let given = || args.iter().map(|arg| self.value_fact(arg, env)).collect();
                self.result_declared(callee, &given, env)
            }
            Node::MethodCall {
                receiver, method, ..
            } => {
                let of = self.fact_at(receiver, env, 0);
                // It means a function of std, and the program has one of that name too.
                if self.std_beside_own(receiver, &of, method, env).is_some() {
                    return None;
                }
                let callee = self.method_callee(receiver, &of, method, env)?;
                self.result_declared(&callee, &|| vec![of.clone()], env)
            }
            _ => None,
        }
    }

    /// The type by which the result of `callee` is declared; `given` are its arguments.
    fn result_declared(&self, callee: &str, given: &Args, env: &Env) -> Option<Fact> {
        let of_std = self.typed_fact(&TypeAnn::ScalarI64);
        match self.read_back(callee, given, env, of_std) {
            read if read.is_read_back() => Some(read),
            _ => match self.declared_ret(callee)?? {
                Ret::Ty(ty) => Some(self.typed_fact(&ty)),
                _ => None,
            },
        }
    }

    /// The facts of the operands `nodes` of one operator, each as it meets the other one.
    pub(super) fn meeting(
        &self,
        nodes: [Option<&Node>; 2],
        facts: [Option<Fact>; 2],
        env: &Env,
    ) -> [Option<Fact>; 2] {
        let ([Some(x), Some(y)], [Some(a), Some(b)]) = (nodes, &facts) else {
            return facts;
        };
        match (self.as_number(b, a, x, env), self.as_number(a, b, y, env)) {
            (None, None) => facts,
            (left, right) => [
                Some(left.unwrap_or_else(|| a.clone())),
                Some(right.unwrap_or_else(|| b.clone())),
            ],
        }
    }

    /// Takes `pattern`, a variant of the enum `of`, an integer with `fact`? Its number is noted
    /// for the build. `false` for each other pair, which [`Decls::pattern_place`] judges.
    pub(super) fn takes_number(&self, pattern: &Pattern, of: &Fact, fact: &Fact) -> bool {
        if self.is_place(of, fact) {
            return true;
        }
        let path = match pattern {
            Pattern::EnumVariant { path, args } if args.is_empty() => path,
            Pattern::Literal(Literal::Ident(path)) => path,
            _ => return false,
        };
        let Some(of) = numbered(of).filter(|of| fact.is_number() && !self.keeps_places(of)) else {
            return false;
        };
        let all = self.numbers_of(&of.name).unwrap_or_default();
        let variant = path.rsplit("::").next().unwrap_or(path);
        let Some((_, _, number)) = all.iter().find(|(name, ..)| name == variant) else {
            return false;
        };
        let one = all.iter().filter(|(_, _, other)| other == number).count() == 1;
        // A number without a known type may be read out of memory, so it can be a place.
        let fits = match fact.num() {
            Num::Literal(..) => true,
            of => of.holds(*number, *number),
        };
        if one && fits {
            let at = std::ptr::from_ref(pattern) as usize;
            self.pattern_numbers.borrow_mut().insert(at, *number);
        }
        one && fits
    }
}

/// Write the number of each pattern of `found` into `copy`, a copy of `module`, and take it out.
pub(super) fn write(module: &Module, copy: &mut Module, found: &mut Numbers) {
    if found.is_empty() {
        return;
    }
    let mut pending: Vec<(&Node, &mut Node)> =
        module.items.iter().zip(copy.items.iter_mut()).collect();
    while let Some((from, to)) = pending.pop() {
        if let (Node::Match { arms, .. }, Node::Match { arms: copies, .. }) = (from, &mut *to) {
            for (arm, copy) in arms.iter().zip(copies) {
                write_pattern(&arm.pattern, &mut copy.pattern, found);
            }
        }
        pending.extend(children_ref(from).into_iter().zip(children_mut(to)));
    }
}

fn write_pattern(from: &Pattern, to: &mut Pattern, found: &mut Numbers) {
    let mut pending = vec![(from, to)];
    while let Some((from, to)) = pending.pop() {
        if let Some(number) = found.remove(&(std::ptr::from_ref(from) as usize)) {
            *to = Pattern::Literal(Literal::Int(number));
            continue;
        }
        match (from, to) {
            (Pattern::Tuple(from), Pattern::Tuple(to))
            | (Pattern::EnumVariant { args: from, .. }, Pattern::EnumVariant { args: to, .. }) => {
                pending.extend(from.iter().zip(to));
            }
            (Pattern::EnumStruct { fields: from, .. }, Pattern::EnumStruct { fields: to, .. }) => {
                let parts = from.iter().zip(to);
                pending.extend(parts.map(|((_, from), (_, to))| (from, to)));
            }
            _ => {}
        }
    }
}
