// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `name = value` as an argument is read as `value` at its place, so the name has to be the name
//! of the parameter there.
//!
//! Judged here: a function and a closure of the file. `patterns::construct` has the variants, and
//! the type check (`call_arity::argument_names`) has the functions of other files, whose
//! declarations this parse does not see, and each method, for it knows the type of the receiver.

use std::collections::BTreeMap;

use super::{Cx, Node, Span};
use crate::ast::Param;
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "E1107";

/// `SourceSpelling::argument_names`: the written names, by the starts of their values.
pub(crate) type Written = BTreeMap<usize, String>;

/// The name that the call gives to the argument `arg`.
fn written_name<'s>(written: &'s Written, arg: &Node) -> Option<&'s str> {
    written.get(&arg.span().start()).map(String::as_str)
}

/// The first argument whose written name is not the name of the parameter at its place: its place,
/// the name, and the parameter that the call takes there.
pub(crate) fn misnamed<'s, 'p>(
    written: &'s Written,
    args: &[Node],
    params: &[&'p str],
) -> Option<(usize, &'s str, &'p str)> {
    let given = args.iter().zip(params).enumerate();
    let mut wrong = given.filter_map(|(at, (arg, param))| {
        let name = written_name(written, arg)?;
        (name != *param).then_some((at, name, *param))
    });
    wrong.next()
}

pub(crate) fn message(name: &str, param: &str) -> String {
    format!(
        "the argument named `{name}` stands where `{param}` is taken: a call gives its values in \
         the order of the parameters, so write them in that order"
    )
}

/// What is said where the parameters have no names that the caller knows.
pub(crate) fn no_names(name: &str, callee: &str) -> String {
    format!(
        "the argument is named `{name}`, and the values of `{callee}` have no names: write them \
         without `{name} =`, in the order that `{callee}` takes them"
    )
}

/// The name of the first argument that has one.
pub(crate) fn first_name<'s>(written: &'s Written, args: &[Node]) -> Option<(usize, &'s str)> {
    let mut names = args.iter().enumerate();
    names.find_map(|(at, arg)| Some((at, written_name(written, arg)?)))
}

/// The parameters of each function of `items` that `value.method(..)` can call, without the
/// receiver.
#[cfg(feature = "std-surface")]
pub(crate) fn methods<'m>(items: &'m [Node], method: &str) -> Vec<Vec<&'m str>> {
    let all = super::names::Names::of(items);
    let targets = all.targets(method, true).into_iter();
    let targets = targets.map(|i| names(&all.bodies()[i].params));
    targets
        .map(|list| list[1.min(list.len())..].to_vec())
        .collect()
}

fn names(params: &[Param]) -> Vec<&str> {
    params.iter().map(|p| p.name.as_str()).collect()
}

impl<'m> Cx<'_, 'm> {
    /// The call of `callee` at `at`. `other.f(..)` is one of another file, which the type check
    /// judges.
    pub(super) fn named(&mut self, callee: &str, args: &[Node], at: Span) {
        let other = || self.qualified.iter().any(|(span, _)| *span == at);
        if first_name(self.written, args).is_none() || other() {
            return;
        }
        let closures = self.closures(callee);
        let lists = match closures.is_empty() {
            false => closures,
            true if self.binds(callee) => return,
            true => match self.names.fns.get(callee) {
                Some(&Some(function)) => vec![names(&function.params)],
                _ => return,
            },
        };
        self.judge(args, &lists);
    }

    /// Refuse the arguments when none of `lists`, the parameters of each callee that is possible,
    /// has their names in their order.
    fn judge(&mut self, args: &[Node], lists: &[Vec<&str>]) {
        let mut wrong = lists.iter().map(|list| misnamed(self.written, args, list));
        let first = wrong.next().flatten();
        if wrong.any(|other| other.is_none()) {
            return;
        }
        if let Some((at, name, param)) = first {
            let said = message(name, param);
            self.refuse(args[at].span(), CODE, said);
        }
    }

    /// The parameters of each closure with this name in the function around.
    fn closures(&self, name: &str) -> Vec<Vec<&'m str>> {
        let mut found = Vec::new();
        if let Some(around) = self.around {
            walk(around, &mut |node: &'m Node| match node {
                Node::Let {
                    name: own, value, ..
                } if own == name => {
                    if let Node::Closure(closure, _) = &**value {
                        found.push(names(&closure.params));
                    }
                }
                _ => {}
            });
        }
        found
    }
}
