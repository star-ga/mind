// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `name = value` as an argument is read as `value` at its place, so the name has to be the name
//! of the parameter there.
//!
//! Judged here: a function and a closure of the file. `patterns::construct` has the variants, and
//! the type check (`call_arity::argument_names`) has the functions of other files, whose
//! declarations this parse does not see, the functions inside of functions, whose places it knows,
//! and each method, for it knows the type of the receiver.

use super::{Cx, Node};
use crate::ast::{ArgumentNames, Param, Span};
use crate::type_checker::nerve_walk::walk;

const CODE: &str = "E1107";

/// The name that the text gives to the argument `arg`, when the parser read one there.
fn written_name<'s>(src: &'s str, names: &ArgumentNames, arg: &Node) -> Option<&'s str> {
    let at = names.get(&(arg.span().start(), arg.span().end()))?;
    src.get(at.start()..at.end())
}

/// The first argument whose written name is not the name of the parameter at its place: its place,
/// the name, and the parameter that the call takes there.
pub(crate) fn misnamed<'s, 'p>(
    src: &'s str,
    names: &ArgumentNames,
    args: &[Node],
    params: &[&'p str],
) -> Option<(usize, &'s str, &'p str)> {
    let given = args.iter().zip(params).enumerate();
    let mut wrong = given.filter_map(|(at, (arg, param))| {
        let name = written_name(src, names, arg)?;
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
pub(crate) fn first_name<'s>(
    src: &'s str,
    names: &ArgumentNames,
    args: &[Node],
) -> Option<(usize, &'s str)> {
    let mut given = args.iter().enumerate();
    given.find_map(|(at, arg)| Some((at, written_name(src, names, arg)?)))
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
    /// A call of `callee` at `at`. One that is written with a module is a call of that module,
    /// and never one of a name here.
    pub(super) fn named(&mut self, callee: &str, args: &[Node], at: Span) {
        let qualified = |(written, _): &(Span, String)| *written == at;
        let unnamed = first_name(self.src, self.argument_names, args).is_none();
        if unnamed || self.qualified.iter().any(qualified) {
            return;
        }
        let closures = self.closures(callee, at);
        let lists = match closures.is_empty() {
            false => closures,
            true if self.inner_function(callee) => return,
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
        let names = self.argument_names;
        let mut wrong = lists
            .iter()
            .map(|list| misnamed(self.src, names, args, list));
        let first = wrong.next().flatten();
        if wrong.any(|other| other.is_none()) {
            return;
        }
        if let Some((at, name, param)) = first {
            let said = message(name, param);
            self.refuse(args[at].span(), CODE, said);
        }
    }

    /// Is `name` a function that stands inside of a function of the file?
    fn inner_function(&self, name: &str) -> bool {
        let mut found = false;
        for item in self.items {
            walk(item, &mut |node: &Node| {
                if let Node::FnDef(around, _) = node {
                    for statement in &around.body {
                        walk(statement, &mut |inner: &Node| {
                            found |= matches!(inner, Node::FnDef(f, _) if f.name == name);
                        });
                    }
                }
            });
        }
        found
    }

    /// The parameters of each closure with this name that the function around binds before `at`:
    /// a call in front of the binding, and one in the body of a closure, reaches no closure.
    fn closures(&self, name: &str, at: Span) -> Vec<Vec<&'m str>> {
        let mut found = Vec::new();
        if let Some(around) = self.around.filter(|_| !self.in_closure) {
            walk(around, &mut |node: &'m Node| match node {
                Node::Let {
                    name: own,
                    value,
                    span,
                    ..
                } if own == name && span.end() <= at.start() => {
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
