// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list or a map whose type says no element: `vec_new()`, `Vec` and `Map` of std, and a value that
//! is `[]` or `{}` on one path. A new one of std holds what the program stores in it, so a name that
//! starts as one, and the result of a store, have the type of the records in it. Nobody can tell
//! which records any other one holds. Where one stands at the place of a list of records, the
//! lowering knows only the elements that release 0.10.8 knew (`release_0108`), and refuses the read
//! of a field.

use crate::ast::{Literal, Node};

use super::super::facts::{Decls, Env, Fact, is_vec};
use super::super::kinds::Aside;
use super::super::slots::Contradicted;
use super::super::written_numbers::tail;
use super::same_layout::holds_record;
use super::type_names::is_collection;
use super::{stores_element, written};

/// Is `fact` the one of a list or a map whose type says no element?
pub(in super::super) fn is_open_list(fact: &Fact) -> bool {
    matches!(fact, Fact::Record(name) if is_collection(name))
}

/// Is `node` a new list or a new map of std?
pub(in super::super) fn is_new(node: &Node) -> bool {
    match written(node) {
        Node::Paren(inner, _) => is_new(inner),
        Node::Call { callee, args, .. } => {
            args.is_empty() && matches!(tail(callee), "vec_new" | "map_new")
        }
        _ => false,
    }
}

/// Has `typed` a list or a map with records where nobody can tell what the one in `open` holds?
pub(super) fn is_untyped(typed: &Fact, open: &Fact) -> bool {
    let unknown = |of: &Fact| matches!(of, Fact::Unknown | Fact::Any | Fact::MaybeStr);
    let part = |a: &Fact, b: &Fact| unknown(b) && holds_record(a) || is_untyped(a, b);
    match (typed, open) {
        (Fact::Elems(a, _) | Fact::Vec(a), Fact::Elems(b, _) | Fact::Vec(b)) => part(a, b),
        (Fact::Map(a, k), Fact::Map(b, l)) => part(a, b) || part(&k.0, &l.0),
        (Fact::Sum(a, e, _), Fact::Sum(b, f, _)) => is_untyped(a, b) || is_untyped(e, f),
        (Fact::Tuple(a, _), Fact::Tuple(b, _)) => a.iter().zip(b).any(|(a, b)| is_untyped(a, b)),
        (Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..), _) => {
            let open = is_open_list(open) || unknown(open) || matches!(open, Fact::Mixed(_));
            open && holds_record(typed)
        }
        _ => false,
    }
}

/// The list, or the map, that std function `callee` gives where it stores the record `stored`.
fn list_of(callee: &str, stored: Fact) -> Fact {
    match tail(callee) {
        "map_insert" => Fact::Map(Box::new(stored), Aside(Box::new(Fact::Unknown))),
        _ => Fact::Vec(Box::new(stored)),
    }
}

impl Decls {
    /// The site of the name `node` that starts as a new list or map, while no store into it is known.
    fn new_name(&self, node: &Node, env: &Env) -> Option<usize> {
        let Node::Lit(Literal::Ident(name), _) = written(node) else {
            return None;
        };
        let bound = env.get(name).filter(|bound| is_open_list(&bound.fact))?;
        let (site, _) = bound.site?;
        let known = &self.contradicted;
        (known.zero_starts.contains(&site) && !known.locals.contains_key(&site)).then_some(site)
    }

    /// Holds the name at `site` nothing but what the program stores in it: does it start as a new list
    /// or map, or with a 0 for "no Vec" beside a `Vec`?
    pub(in super::super) fn takes_stores(&self, site: usize, first: &Fact, later: &Fact) -> bool {
        let empty = is_open_list(first) || is_vec(later);
        empty && self.contradicted.zero_starts.contains(&site)
    }

    /// Is `value` a store into the name at `site`, which starts as a new list or map? Each one counts,
    /// also where it changes nothing in what the name holds.
    pub(in super::super) fn is_first_store(&self, site: usize, held: &Fact, value: &Node) -> bool {
        is_open_list(held) && !is_new(value) && self.contradicted.zero_starts.contains(&site)
    }

    /// `fact`, the one of the result of `callee(args)`: a store of a record gives the list that it
    /// changes.
    pub(in super::super) fn stored_list(
        &self,
        callee: &str,
        args: &[Node],
        fact: Fact,
        env: &Env,
    ) -> Fact {
        let (Some(of), Some(value)) = (args.first(), args.last()) else {
            return fact;
        };
        if !is_open_list(&fact) || !stores_element(callee, args.len() - 1) {
            return fact;
        }
        let stored = self.value_fact(value, env);
        if !holds_record(&stored) {
            return fact;
        }
        match self.value_fact(of, env) {
            held @ (Fact::Elems(..) | Fact::Vec(_) | Fact::Map(..)) if holds_record(&held) => held,
            Fact::Elems(of, _) if *of == Fact::Never => list_of(callee, stored),
            _ if is_new(of) || self.new_name(of, env).is_some() => list_of(callee, stored),
            _ => fact,
        }
    }

    /// Record what the std function `callee` stores in a list or a map whose type says no element.
    pub(in super::super) fn note_store(
        &self,
        callee: &str,
        args: &[&Node],
        env: &Env,
        out: &mut Contradicted,
    ) {
        let (Some(of), Some(value)) = (args.first(), args.last()) else {
            return;
        };
        if !stores_element(callee, args.len() - 1) || is_new(of) {
            return;
        }
        let held = self.value_fact(of, env);
        if !is_open_list(&held) {
            return;
        }
        let stored = self.value_fact(value, env);
        match (self.new_name(of, env), holds_record(&stored)) {
            (Some(site), true) => drop(out.add_local(site, list_of(callee, stored))),
            (Some(site), false) => drop(out.add_local(site, held)),
            (None, true) => self.note_filled(),
            (None, false) => {}
        }
    }
}
