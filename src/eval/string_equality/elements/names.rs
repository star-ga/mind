// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which names have a written type (see [`super`]). A name that gets the type of a binding, a
//! field or a result has it surely. A name that only takes such a value apart (a tuple `let`, a
//! pattern, a row of a loop) has it too, but what is stored there only gets a warning.

use std::collections::BTreeSet;
use std::rc::Rc;

use crate::ast::{Literal, Node, Param, Pattern, TypeAnn};

use super::super::RefusedKind;
use super::super::facts::{Decls, Env, Fact, Ret, generic, site, typed};
use super::super::slots::{Contradicted, is_null};
use super::open_lists::is_new;

/// The key under which a scope marks the parameter `name` whose type parameter calls give a
/// record and also another value. No name of a program has this form.
fn mixed_key(name: &str) -> String {
    generic("mixed", name)
}

impl Decls {
    /// Mark in `env` each parameter whose record is only one of the values that calls give it.
    pub(in super::super) fn mark_mixed(
        &self,
        mut env: Env,
        owner: Option<&str>,
        params: &[Param],
        type_params: &[String],
    ) -> Env {
        let Some(owner) = owner else {
            return env;
        };
        for param in params {
            let TypeAnn::Named(ty) = &param.ty else {
                continue;
            };
            let others = typed::others(&generic(&self.keyed(owner), ty));
            if !type_params.contains(ty) || !self.contradicted.learned.contains_key(&others) {
                continue;
            }
            let record = |fact: &Fact| matches!(fact, Fact::Record(_) | Fact::Boxed(_));
            let bound = env.get(&param.name).filter(|b| record(&b.fact)).cloned();
            if let Some(bound) = bound {
                Rc::make_mut(&mut env).insert(mixed_key(&param.name), bound);
            }
        }
        env
    }

    /// Is `value` a parameter that [`Self::mark_mixed`] marked, and not a name that hides it?
    pub(super) fn is_mixed_param(&self, value: &Node, env: &Env) -> bool {
        match value {
            Node::Paren(inner, _) => self.is_mixed_param(inner, env),
            Node::Lit(Literal::Ident(name), _) => {
                let marked = env.get(&mixed_key(name));
                let here = env.get(name);
                marked.zip(here).is_some_and(|(a, b)| a.site == b.site)
            }
            _ => false,
        }
    }

    /// Is the element type of the collection `node` written somewhere: at its binding, at a field
    /// or at the result of a function? `Some(false)`: only for what it is a part of.
    pub(in super::super) fn written_type(&self, node: &Node, env: &Env) -> Option<bool> {
        match node {
            Node::Paren(inner, _) => self.written_type(inner, env),
            Node::Lit(Literal::Ident(name), _) => {
                let (at, declared) = env.get(name)?.site?;
                if declared || self.contradicted.typed_starts.contains(&at) {
                    return Some(true);
                }
                let derived = self.contradicted.derived_starts.contains(&at);
                derived.then_some(false)
            }
            Node::FieldAccess {
                receiver, field, ..
            } => match field.starts_with(|c: char| c.is_ascii_digit()) {
                true => self.written_type(receiver, env),
                false => Some(true),
            },
            Node::IndexAccess { receiver, .. } | Node::MethodCall { receiver, .. } => {
                self.written_type(receiver, env)
            }
            Node::Call { callee, .. } => {
                matches!(self.declared_ret(callee), Some(Some(Ret::Ty(_)))).then_some(true)
            }
            _ => None,
        }
    }

    /// The struct that the literal `name { .. }` makes: `lib.R { .. }` is one of another module.
    pub(in super::super) fn literal_struct(&self, name: &str) -> Option<String> {
        if self.knows_struct(name) {
            return Some(name.to_string());
        }
        match self.struct_fact(name) {
            Fact::Record(name) if self.knows_struct(&name) => Some(name),
            _ => None,
        }
    }

    /// Run `judge` and give each new refusal of it as a warning.
    pub(super) fn only_warns(&self, judge: impl FnOnce()) {
        let refusals = self.refused_places();
        judge();
        self.soften(&refusals);
    }

    /// Run `judge`; a refusal of it that `before` does not give too stays a warning. What `before`
    /// finds is dropped.
    pub(in super::super) fn warns_beyond(&self, before: impl FnOnce(), judge: impl FnOnce()) {
        let kept = self.misplaced.take();
        let unfit = self.unfit.borrow().clone();
        before();
        let mut refusals = self.refused_places();
        *self.misplaced.borrow_mut() = kept;
        *self.unfit.borrow_mut() = unfit;
        refusals.append(&mut self.refused_places());
        judge();
        self.soften(&refusals);
    }

    /// The places that have a refusal.
    fn refused_places(&self) -> BTreeSet<(usize, usize)> {
        self.misplaced
            .borrow()
            .iter()
            .filter(|(_, found)| !found.warns())
            .map(|(at, _)| *at)
            .collect()
    }

    /// Make each refusal outside of the places `refusals` a warning.
    fn soften(&self, refusals: &BTreeSet<(usize, usize)>) {
        for (at, found) in self.misplaced.borrow_mut().iter_mut() {
            let by_name = found.kind == RefusedKind::Type;
            if !found.warns() && !by_name && !refusals.contains(at) {
                found.kind = RefusedKind::ReadAs(false);
            }
        }
    }

    /// [`Self::stores_contradiction`] after [`Self::refuses_store`] for the same value: where
    /// that one only warns for the `receiver`, this second judgement does so too.
    pub(in super::super) fn stores_beside(
        &self,
        receiver: &Node,
        element: &Fact,
        value: &Node,
        env: &Env,
    ) -> bool {
        if self.written_type(receiver, env) != Some(false) {
            return self.stores_contradiction(element, value, env);
        }
        let mut stored = false;
        self.only_warns(|| stored = self.stores_contradiction(element, value, env));
        stored
    }

    /// The fact of the name `var` that runs over `collection`. A row of a collection with a written
    /// type has one too.
    pub(in super::super) fn row_fact(
        &self,
        var: &String,
        collection: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) -> Fact {
        if self.written_type(collection, env).is_some() {
            out.derived_starts.insert(site(var));
        }
        self.element_fact(collection, env)
    }

    /// Note the `names` that take `value` apart: those of a value of a written type have one too.
    pub(in super::super) fn takes_apart(
        &self,
        names: &[String],
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        if self.written_type(value, env).is_some() {
            out.derived_starts.extend(names.iter().map(site));
        }
    }

    /// [`Self::takes_apart`] for the names of `pattern`, matched against `value`.
    pub(in super::super) fn matched(
        &self,
        pattern: &Pattern,
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        if self.written_type(value, env).is_none() {
            return;
        }
        let mut pending = vec![pattern];
        while let Some(pattern) = pending.pop() {
            match pattern {
                Pattern::Ident(name) => {
                    out.derived_starts.insert(site(name));
                }
                Pattern::Tuple(args) | Pattern::EnumVariant { args, .. } => pending.extend(args),
                Pattern::EnumStruct { fields, .. } => {
                    pending.extend(fields.iter().map(|(_, part)| part));
                }
                Pattern::Literal(_) | Pattern::Wildcard => {}
            }
        }
    }

    /// Note a local without a written type that starts as a collection of a written type.
    pub(in super::super) fn begins(
        &self,
        name: &String,
        ann: &Option<TypeAnn>,
        value: &Node,
        env: &Env,
        out: &mut Contradicted,
    ) {
        if ann.is_none() {
            match self.written_type(value, env) {
                Some(true) => {
                    out.typed_starts.insert(site(name));
                }
                Some(false) => {
                    out.derived_starts.insert(site(name));
                }
                None => {}
            }
            if is_null(value) || is_new(value) {
                out.zero_starts.insert(site(name));
            }
            if self.number_on_a_way(value, env) {
                (out.number_ways).insert((site(name), value.span().end(), true));
            }
        }
        self.note_table(name, value, env);
    }
}
