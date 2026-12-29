// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The rule of the native back end for a function of std that changes its first argument, such as
//! `vec_push`. The runtime of the MLIR route changes the record in place. The text of std that a
//! native image holds gives a new record back, and the old one keeps its length. The two agree
//! when the result goes back into the same place, or when nobody reads the old value any more.
//!
//! `roots` has the rule that a program obeys: the result goes back to the name at the root of the
//! change. The walk of [`super::Walk`] finds the reads behind a change. Here is what it cannot follow, so
//! a change of it is refused: a result that nobody takes, a field or an element whose result goes
//! elsewhere, and a value that a record, a list or a function of the program may hold too.

use std::collections::{BTreeMap, BTreeSet};

use super::parts::{Open, own_functions, path};
use super::second_name::changing;
use super::{Walk, nerve_walk};
use crate::ast::{FnDefData, Module, Node, TypeAnn};

mod calls;
mod roots;
mod table;
use calls::Calls;
pub(super) use table::changes_first;

/// The functions of the file that push into a parameter, with its number and the word for it.
#[derive(Default)]
pub(super) struct Changing {
    pub(super) by: BTreeMap<String, (usize, &'static str)>,
    /// The rule of this file: each value that std changes counts, a list too.
    pub(super) strict: bool,
    /// The place of a push into a second parameter of one function: the table has one for each.
    pub(super) twice: Option<usize>,
}

impl Changing {
    pub(super) fn empty(strict: bool) -> Self {
        Changing {
            strict,
            ..Self::default()
        }
    }

    /// The number of the argument that a call of the function `callee` of the file changes.
    pub(super) fn argument(&self, callee: &str) -> Option<usize> {
        self.by.get(callee).map(|(at, _)| *at)
    }
}

/// The functions of the program that give a parameter back or put it into a record or a list,
/// with the numbers of these parameters.
type Lent = BTreeMap<String, BTreeSet<usize>>;

#[derive(Default)]
pub(super) struct Strict {
    lent: Lent,
    /// The program changes a value that stands in a field or in an element.
    deep: bool,
}

/// The place of the first change whose old value the program can still read.
pub(crate) fn second_name_of_a_change(module: &Module, text: &str) -> Option<usize> {
    let own = own_functions(module);
    let table = changing(module, &own, true);
    let calls = Calls {
        own: &own,
        table: &table,
        lent: lent(module),
        text,
    };
    let mut found = BTreeMap::new();
    let deep = calls.places(module, &mut found);
    if let Some(at) = table.twice {
        found.insert((at, at), String::new());
    }
    for item in &module.items {
        calls.dropped(item, true, &mut found);
    }
    let strict = Strict {
        lent: calls.lent,
        deep,
    };
    let mut walk = Walk {
        changing: Some(table),
        own,
        strict: Some(strict),
        found,
        ..Walk::default()
    };
    module.items.iter().for_each(|item| walk.node(item));
    let read = walk.found.into_keys().next().map(|(start, _)| start);
    let root = roots::refused(module, &walk.own).into_iter().next();
    // The rule names the call to repair; the walk may stop at a harmless line in front of it.
    root.or(read)
}

/// The name of an unseen holder of the value of `path`. No path of a program has a bracket.
fn unseen(path: &str) -> String {
    format!("({path})")
}

pub(super) fn is_unseen(path: &str) -> bool {
    path.starts_with('(')
}

fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) | Node::Ref { inner, .. } => bare(inner),
        other => other,
    }
}

/// The value that ends each way through `node`.
fn ends<'a>(node: &'a Node, out: &mut Vec<&'a Node>) {
    let mut last = |body: &'a [Node]| body.last().into_iter().for_each(|node| ends(node, out));
    match bare(node) {
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            last(then_branch);
            last(else_branch.as_deref().unwrap_or_default());
        }
        Node::Block { stmts, .. } => last(stmts),
        Node::Region { body, .. } => last(body),
        Node::Match { arms, .. } => arms.iter().for_each(|arm| ends(&arm.body, out)),
        Node::Return {
            value: Some(value), ..
        } => ends(value, out),
        other => out.push(other),
    }
}

/// The values that `node` puts into a record, a list or a place of one.
fn stored(node: &Node) -> Vec<&Node> {
    match node {
        Node::StructLit { fields, .. } => fields.iter().map(|field| &field.value).collect(),
        Node::ArrayLit { elements, .. } | Node::Tuple { elements, .. } => elements.iter().collect(),
        Node::MethodCall { args, .. } => args.iter().collect(),
        Node::FieldAssign { value, .. } | Node::IndexAssign { value, .. } => vec![value],
        _ => Vec::new(),
    }
}

/// The variable that `node` is, is a part of or takes an element from.
fn root(node: &Node) -> Option<&str> {
    match bare(node) {
        Node::Lit(crate::ast::Literal::Ident(name), _) => Some(name),
        Node::FieldAccess { receiver, .. }
        | Node::IndexAccess { receiver, .. }
        | Node::MethodCall { receiver, .. } => root(receiver),
        _ => None,
    }
}

fn is_number(ty: Option<&TypeAnn>) -> bool {
    match ty {
        None => true,
        Some(TypeAnn::Named(name)) => {
            name == "unit"
                || name
                    .strip_prefix(['i', 'u'])
                    .is_some_and(|n| n.parse::<u8>().is_ok())
        }
        Some(ty) => matches!(
            ty,
            TypeAnn::ScalarI64
                | TypeAnn::ScalarI32
                | TypeAnn::ScalarU32
                | TypeAnn::ScalarF32
                | TypeAnn::ScalarF64
                | TypeAnn::ScalarBool
        ),
    }
}

fn lent(module: &Module) -> Lent {
    let mut found = Lent::new();
    loop {
        let before = found.values().map(BTreeSet::len).sum::<usize>();
        for item in &module.items {
            nerve_walk::walk(item, &mut |node| {
                if let Node::FnDef(fd, _) = node {
                    let numbers = lent_by(fd, &found);
                    if !numbers.is_empty() {
                        found.entry(fd.name.clone()).or_default().extend(numbers);
                    }
                }
            });
        }
        if found.values().map(BTreeSet::len).sum::<usize>() == before {
            return found;
        }
    }
}

/// The parameters that `fd` gives back or stores. A name that took a part of one counts as it.
fn lent_by(fd: &FnDefData, known: &Lent) -> BTreeSet<usize> {
    let mut names: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
    for (at, param) in fd.params.iter().enumerate() {
        if !is_number(Some(&param.ty)) {
            names.insert(&param.name, BTreeSet::from([at]));
        }
    }
    let mut out = BTreeSet::new();
    // Two rounds: a loop hands a name on that a later statement of it bound.
    for _ in 0..2 {
        for stmt in &fd.body {
            nerve_walk::walk(stmt, &mut |node| {
                let of = |value: &Node, names: &BTreeMap<&str, BTreeSet<usize>>| {
                    let mut last = Vec::new();
                    ends(value, &mut last);
                    let roots = last.into_iter().flat_map(|value| roots(value, known));
                    let numbers = roots.filter_map(|name| names.get(name));
                    numbers.flatten().copied().collect::<BTreeSet<usize>>()
                };
                match node {
                    Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
                        let from = of(value, &names);
                        names.entry(name).or_default().extend(from);
                    }
                    Node::ForEach {
                        var, collection, ..
                    } => {
                        let from = of(collection, &names);
                        names.entry(var).or_default().extend(from);
                    }
                    Node::Return {
                        value: Some(value), ..
                    } if !is_number(fd.ret_type.as_ref()) => out.extend(of(value, &names)),
                    _ => {}
                }
                stored(node)
                    .into_iter()
                    .for_each(|value| out.extend(of(value, &names)));
            });
        }
        if let (Some(last), false) = (fd.body.last(), is_number(fd.ret_type.as_ref())) {
            let mut values = Vec::new();
            ends(last, &mut values);
            for name in values.into_iter().flat_map(|value| roots(value, known)) {
                out.extend(names.get(name).into_iter().flatten());
            }
        }
    }
    out
}

/// The variables whose value `value` may be or hold.
fn roots<'a>(value: &'a Node, lent: &Lent) -> Vec<&'a str> {
    match bare(value) {
        Node::Call { callee, args, .. } => {
            let given = lent.get(callee).into_iter().flatten();
            given.filter_map(|at| root(args.get(*at)?)).collect()
        }
        other => root(other).into_iter().collect(),
    }
}

impl Walk {
    /// The change `node` ends a way: the value of the branch is the new one, and the old name
    /// keeps the old one.
    pub(super) fn change_at_end(&mut self, node: &Node) {
        if let (true, Some(change)) = (self.strict.is_some(), self.changed(node)) {
            self.open.add(change.open(node));
        }
    }

    /// `name` may have a value that a place holds which the walk does not see.
    pub(super) fn hold(&mut self, name: &str) {
        if self.strict.is_some() {
            self.same.add(&unseen(name), name);
        }
    }

    /// The names whose value `node` gives to a place that the walk does not see, and the name that
    /// takes such a value.
    pub(super) fn hold_parts(&mut self, node: &Node) {
        let Some(strict) = &self.strict else { return };
        let mut values = Vec::new();
        stored(node)
            .into_iter()
            .for_each(|value| ends(value, &mut values));
        let mut held: Vec<String> = values.into_iter().filter_map(path).collect();
        let mut taken = None;
        match node {
            Node::Call { callee, args, .. } => {
                let given = strict.lent.get(callee).into_iter().flatten();
                held.extend(given.filter_map(|at| path(args.get(*at)?)));
            }
            Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
                let mut last = Vec::new();
                ends(value, &mut last);
                let plain = last.len() == 1 && path(value).is_some_and(|path| !path.contains('.'));
                let old = |value: &Node| match value {
                    Node::Call { callee, args, .. } => {
                        let mut given = strict.lent.get(callee).into_iter().flatten();
                        given.any(|at| {
                            let given = args.get(*at).and_then(root);
                            given.is_some_and(|given| given != name)
                        })
                    }
                    other => root(other).is_some_and(|of| of != name),
                };
                taken = (!plain && last.into_iter().any(old)).then(|| name.clone());
            }
            _ => {}
        }
        let (deep, span) = (strict.deep, node.span());
        for path in held {
            // The place that holds the value reads it later.
            self.open.read(&path, &mut self.found);
            self.hold(&path);
            if deep {
                self.open.add(Open {
                    path,
                    at: (span.start(), span.end()),
                    message: String::new(),
                });
            }
        }
        if let Some(name) = taken {
            self.hold(&name);
        }
    }
}
