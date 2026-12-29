// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The fact of the value of a list of statements, the scope at its last one, and the judgement
//! of the value that a function body ends in.

use std::cell::OnceCell;
use std::rc::Rc;

use crate::ast::{FnDefData, Module, Node};

use super::super::facts::{Bound, Decls, Env, Fact, tuple_parts};
use super::super::kinds::Num;
use super::super::members::is_store;
use super::super::slots::Contradicted;
use super::OPEN_END;
use crate::type_checker::nerve_walk::any;

/// `env` as the scope that judges what a function with the result `of` gives, where a way without a
/// value has the fact `none`.
fn open_end(env: &Env, of: Fact, none: Fact) -> Env {
    let end = Bound {
        fact: none,
        site: None,
        shape: Some(of),
    };
    let mut judged = env.clone();
    Rc::make_mut(&mut judged).insert(OPEN_END.to_string(), end);
    judged
}

/// Is `of` a number or an enum? Beside such a value a collection is none.
fn is_value(of: &Fact) -> bool {
    of.is_number() || matches!(of, Fact::Enum(..))
}

/// Does `env` judge what a function gives whose result is such a value?
fn ends_in_a_value(env: &Env) -> bool {
    let result = env.get(OPEN_END).and_then(|end| end.shape.as_ref());
    result.is_some_and(is_value)
}

/// What the ways that end in no store give in a function without a written result.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Beside {
    /// A list, a map or a set on each way.
    Collection,
    /// No line shows the type of the value.
    Unseen,
    Value,
}

/// The judgement of the ends of the functions of a file. Its declarations are read one time, for the
/// first function that asks.
pub(crate) struct Ends<'m> {
    module: &'m Module,
    decls: OnceCell<Decls>,
}

impl<'m> Ends<'m> {
    pub(crate) fn of(module: &'m Module) -> Self {
        let decls = OnceCell::new();
        Ends { module, decls }
    }

    /// What `def`, a function of the file, gives beside its stores. A line that returns a value is
    /// another way out: the store gives none then.
    pub(crate) fn beside_stores(&self, def: &FnDefData) -> Beside {
        let returns = |node: &Node| matches!(node, Node::Return { value: Some(_), .. });
        if def.body.iter().any(|stmt| any(stmt, &returns)) {
            return Beside::Value;
        }
        let items = || self.module.items.iter().collect::<Vec<_>>();
        let decls = self.decls.get_or_init(|| Decls::new(self.module, &items()));
        let env = open_end(&decls.fn_env(def), Fact::NUMBER, Fact::Never);
        match decls.tail_of(&def.body, &env).map(|(_, fact, _)| fact) {
            Some(Fact::Elems(..) | Fact::Map(..) | Fact::Vec(_)) => Beside::Collection,
            None | Some(Fact::Unknown | Fact::Any | Fact::MaybeStr | Fact::Never) => Beside::Unseen,
            Some(_) => Beside::Value,
        }
    }
}

/// Does every way through `node` leave the list that holds it?
fn diverges(node: &Node) -> bool {
    let list = |stmts: &[Node]| stmts.iter().any(diverges);
    match node {
        Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => true,
        Node::Block { stmts, .. } => list(stmts),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => list(then_branch) && list(other),
        Node::Match { arms, .. } => !arms.is_empty() && arms.iter().all(|arm| diverges(&arm.body)),
        _ => false,
    }
}

impl Decls {
    /// The scope after the bindings of `init`; `None` when a statement of it leaves the list.
    pub(in super::super) fn scope_after(
        &self,
        init: &[Node],
        env: &Env,
        depth: usize,
    ) -> Option<Env> {
        // A binding of this list has the fact every recorded store into it
        // leaves it (`Decls::local_fact`).
        let mut env = env.clone();
        for stmt in init {
            match stmt {
                Node::Let {
                    name, ann, value, ..
                } => {
                    let fact = self.binding_fact(ann.as_ref(), value, &env, depth);
                    let says = self.let_says(ann.as_ref(), value, &env);
                    self.bind_site(&mut env, name, fact, ann.is_some(), says);
                }
                Node::LetTuple { names, value, .. } => {
                    let whole = self.fact_at(value, &env, depth);
                    let says = whole.is_read_back().then(|| whole.clone());
                    let parts = tuple_parts(whole, names.len());
                    let mut bound = env.clone();
                    for (name, fact) in names.iter().zip(parts) {
                        self.bind_site(&mut bound, name, fact, false, says.clone());
                    }
                    env = bound;
                }
                // A diverging statement: the list produces no value.
                stmt if diverges(stmt) => return None,
                _ => {}
            }
        }
        Some(env)
    }

    /// The fact of the value a statement list produces: its last statement,
    /// after the list's own bindings.
    pub(in super::super) fn block_fact(&self, stmts: &[Node], env: &Env, depth: usize) -> Fact {
        let Some((last, init)) = stmts.split_last() else {
            return super::no_value(env);
        };
        let scope = self.scope_after(init, env, depth);
        scope.map_or(Fact::Never, |env| self.end_fact(last, &env, depth))
    }

    /// The fact of `last`, the statement that ends a way. A store in a collection, `v.push(1)`, gives
    /// the collection, but as the end of a function whose result is a number or an enum it gives no
    /// value: the warning `no_value` names that way.
    pub(in super::super) fn end_fact(&self, last: &Node, env: &Env, depth: usize) -> Fact {
        match last {
            Node::Paren(inner, _) => self.end_fact(inner, env, depth),
            Node::MethodCall {
                receiver, method, ..
            } if is_store(method) && ends_in_a_value(env) => {
                let (of, fact) = (
                    self.fact_at(receiver, env, depth),
                    self.fact_at(last, env, depth),
                );
                // A method of the program gives what it declares.
                match of == fact && matches!(of, Fact::Elems(..) | Fact::Map(..)) {
                    true => super::no_value(env),
                    false => fact,
                }
            }
            last => self.fact_at(last, env, depth),
        }
    }

    /// Judge `value`, the last statement of the function `owner`, in the scope `inner` of the
    /// body. A refusal that the parameters alone, the scope `outer`, do not give needs the kind
    /// of a local of the body: it stays a warning.
    pub(in super::super) fn tail_flow(
        &self,
        owner: &str,
        (value, fact): (&Node, &Fact),
        [outer, inner]: [&Env; 2],
        out: &mut Contradicted,
    ) {
        if Rc::ptr_eq(outer, inner) {
            return self.return_flow(owner, value, fact, inner, out);
        }
        self.warns_beyond(
            || self.return_flow(owner, value, fact, outer, &mut Contradicted::default()),
            || self.return_flow(owner, value, fact, inner, out),
        );
    }

    /// The last statement of the function body `body`, its fact, and the scope that judges it:
    /// a name there is the local of the body, not the parameter that it hides. `None` when the
    /// last statement is not reached.
    pub(in super::super) fn tail_of<'a>(
        &self,
        body: &'a [Node],
        env: &Env,
    ) -> Option<(&'a Node, Fact, Env)> {
        let (last, init) = body.split_last()?;
        let at = self.scope_after(init, env, 0)?;
        let fact = self.end_fact(last, &at, 0);
        Some((last, fact, at))
    }

    /// [`Self::tail_of`] for the whole body of a function whose declared result has the fact
    /// `result`. Where no result is written, a way that ends in a store gives no value beside one
    /// that gives a number or an enum, as a way that ends in an assignment: a read has the warning.
    pub(in super::super) fn result_of<'a>(
        &self,
        body: &'a [Node],
        env: &Env,
        result: Option<Fact>,
    ) -> Option<(&'a Node, Fact, Env)> {
        let judged = |env: &Env| {
            let (last, fact, mut at) = self.tail_of(body, env)?;
            Rc::make_mut(&mut at).remove(OPEN_END);
            Some((last, fact, at))
        };
        if let Some(of) = result {
            return judged(&open_end(env, of, Fact::Never));
        }
        let tail = judged(env)?;
        if is_value(&tail.1) {
            return Some(tail);
        }
        let beside = judged(&open_end(env, Fact::NUMBER, Fact::NOTHING))?;
        let returns = |node: &Node| matches!(node, Node::Return { value: Some(_), .. });
        let other = match beside.1.num() {
            Num::NoValue(_) => body.iter().any(|stmt| any(stmt, &returns)),
            _ => is_value(&beside.1),
        };
        Some(if other { beside } else { tail })
    }
}
