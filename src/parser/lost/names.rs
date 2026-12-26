// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the declarations of one file say: the functions, the constants, and which functions
//! are seen to print, to store or to change a value of their caller. A function of another
//! file is not judged: nothing is said about it.

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet};

use super::const_runs::{is_made, made_memory};
use super::{Literal, Node, node_children_ref};
use crate::ast::{FnDefData, Pattern, TraitMethodSig, TypeAnn};

/// Methods of a container that change it.
const CHANGING: [&str; 7] = [
    "push", "pop", "insert", "remove", "clear", "append", "extend",
];

#[derive(Default)]
pub(super) struct Names<'m> {
    /// `None`: two declarations of this name.
    pub(super) fns: BTreeMap<&'m str, Option<&'m FnDefData>>,
    pub(super) traits: BTreeMap<&'m str, &'m [TraitMethodSig]>,
    pub(super) extern_consts: BTreeSet<&'m str>,
    pub(super) aliases: BTreeSet<&'m str>,
    /// The structs, the enums and the aliases of the file.
    pub(super) types: BTreeSet<&'m str>,
    /// Each function and each method of an `impl`, in the order of the file.
    bodies: Vec<&'m FnDefData>,
    /// Worked out at the first question, for most files have none.
    acts: OnceCell<Vec<Acts<'m>>>,
}

/// What a function or a value does, and the calls in it.
#[derive(Default)]
struct Acts<'m> {
    prints: bool,
    alters: bool,
    calls: Vec<Called<'m>>,
}

struct Called<'m> {
    name: &'m str,
    method: bool,
    /// Does it take a value that the code around it did not make?
    given: bool,
}

/// The names that a function makes itself, and its parameters that it holds as a copy.
#[derive(Default)]
struct Own<'m> {
    made: BTreeSet<&'m str>,
    copies: BTreeSet<&'m str>,
    /// The names that hold memory that the function made (`const_runs`).
    memory: BTreeSet<&'m str>,
}

impl<'m> Names<'m> {
    pub(super) fn of(items: &'m [Node]) -> Self {
        let mut names = Names::default();
        names.collect(items);
        names
    }

    fn collect(&mut self, items: &'m [Node]) {
        for item in items {
            match item {
                Node::FnDef(function, _) => {
                    let name = function.name.as_str();
                    let first = !self.fns.contains_key(name);
                    self.fns.insert(name, first.then_some(&**function));
                    self.bodies.push(function);
                }
                Node::TraitDef { name, methods, .. } => _ = self.traits.insert(name, methods),
                Node::ImplBlock { methods, .. } => {
                    let methods = methods.iter().filter_map(|m| match m {
                        Node::FnDef(function, _) => Some(&**function),
                        _ => None,
                    });
                    self.bodies.extend(methods);
                }
                Node::ExternConst { name, .. } => _ = self.extern_consts.insert(name),
                Node::TypeAlias { name, .. } => {
                    self.aliases.insert(name);
                    self.types.insert(name);
                }
                Node::StructDef { name, .. } | Node::EnumDef { name, .. } => {
                    self.types.insert(name);
                }
                Node::Block { stmts, .. } => self.collect(stmts),
                _ => {}
            }
        }
    }

    /// Each function and each method of an `impl`, in the order of the file.
    pub(super) fn bodies(&self) -> &[&'m FnDefData] {
        &self.bodies
    }

    /// The functions of this file that a call of `name` may reach, by their place in `bodies`.
    pub(super) fn targets(&self, name: &str, method: bool) -> Vec<usize> {
        let call = Called {
            name,
            method,
            given: false,
        };
        let all = 0..self.bodies.len();
        all.filter(|&i| call.reaches(self.bodies[i])).collect()
    }

    /// Is it seen that `node` prints, or stores into memory that it did not make?
    pub(super) fn prints(&self, node: &'m Node) -> bool {
        let own = Own {
            memory: made_memory(&[node], std::iter::empty()),
            ..Own::default()
        };
        let here = Acts::of([node], &own);
        here.prints || here.calls.iter().any(|c| self.known(c).any(|f| f.prints))
    }

    /// Is it seen that a second run of `node` does more than the first one?
    pub(super) fn alters(&self, node: &'m Node) -> bool {
        let here = Acts::of([node], &Own::default());
        let does = |c: &Called<'_>| self.known(c).any(|f| f.prints || c.given && f.alters);
        here.prints || here.alters || here.calls.iter().any(does)
    }

    /// The functions of this file that `call` may reach.
    fn known(&self, call: &Called<'_>) -> impl Iterator<Item = &Acts<'m>> {
        let of = |f: &&FnDefData| call.reaches(f);
        let at: Vec<usize> = (0..self.bodies.len())
            .filter(|&i| of(&self.bodies[i]))
            .collect();
        at.into_iter().map(|i| &self.acts()[i])
    }

    fn acts(&self) -> &[Acts<'m>] {
        self.acts.get_or_init(|| {
            let mut acts: Vec<Acts<'m>> = self.bodies.iter().map(|f| Acts::of_fn(f)).collect();
            let mut by_end: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
            for (i, function) in self.bodies.iter().enumerate() {
                let name = function.name.as_str();
                let ends = name.match_indices('_').map(|(at, _)| &name[at + 1..]);
                ends.chain([name])
                    .for_each(|end| by_end.entry(end).or_default().push(i));
            }
            let reached = |c: &Called<'_>| -> Vec<(usize, bool)> {
                let all = by_end.get(c.name).into_iter().flatten();
                let real = all.filter(|&&i| c.reaches(self.bodies[i]));
                real.map(|&i| (i, c.given)).collect()
            };
            let calls: Vec<Vec<(usize, bool)>> = acts
                .iter()
                .map(|a| a.calls.iter().flat_map(reached).collect())
                .collect();
            loop {
                let mut changed = false;
                for (i, called) in calls.iter().enumerate() {
                    let prints = called.iter().any(|&(f, _)| acts[f].prints);
                    let alters = called.iter().any(|&(f, given)| given && acts[f].alters);
                    changed |= prints && !acts[i].prints || alters && !acts[i].alters;
                    acts[i].prints |= prints;
                    acts[i].alters |= alters;
                }
                if !changed {
                    return acts;
                }
            }
        })
    }
}

/// Types that are no record: a function that takes one first is the method of another value
/// only under its full name (`string_trim`).
const PLAIN: [&str; 21] = [
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "isize", "usize", "f32", "f64", "bool",
    "string", "str", "array", "Vec", "vec", "map", "set", "slice",
];

impl Called<'_> {
    /// `x.step()` calls the method `step` of an `impl`, or a function `.._step` that takes a
    /// record first: `pt_step(p: Pt)`, or one through an alias of `Pt`. A function that only ends
    /// in `_step` and takes a number, or nothing, is no method of anything.
    fn reaches(&self, function: &FnDefData) -> bool {
        let name = function.name.as_str();
        if name == self.name {
            return true;
        }
        let owner = name.strip_suffix(self.name);
        let Some(owner) = owner.and_then(|owner| owner.strip_suffix('_')) else {
            return false;
        };
        self.method
            && receiver_of(function)
                .is_some_and(|of| owner == of.to_lowercase() || !PLAIN.contains(&of))
    }
}

/// The type of the first parameter, without its module, when it is written as a name.
fn receiver_of(function: &FnDefData) -> Option<&str> {
    let mut ty = &function.params.first()?.ty;
    while let TypeAnn::Ref { target, .. } = ty {
        ty = target;
    }
    match ty {
        TypeAnn::Named(name) | TypeAnn::Generic { name, .. } => name.rsplit(['.', ':']).next(),
        _ => None,
    }
}

impl<'m> Acts<'m> {
    fn of_fn(function: &'m FnDefData) -> Self {
        let mut own = Own::default();
        function.body.iter().for_each(|n| bound(n, &mut own.made));
        // `[T; N]` is given by value, a record by reference.
        let copies = function.params.iter();
        let copies = copies.filter(|p| matches!(p.ty, TypeAnn::Array { .. }));
        own.copies = copies.map(|p| p.name.as_str()).collect();
        let body: Vec<&Node> = function.body.iter().collect();
        let params = function.params.iter().map(|p| p.name.as_str());
        own.memory = made_memory(&body, params);
        Self::of(&function.body, &own)
    }

    fn of(nodes: impl IntoIterator<Item = &'m Node>, own: &Own<'_>) -> Self {
        let mut acts = Self::default();
        nodes.into_iter().for_each(|n| acts.add(n, own));
        acts
    }

    // shortcut: a second name of a parameter (`let q = p; q.n = 1`) is not followed; that
    // needs the values of names, which the type check has.
    fn add(&mut self, node: &'m Node, own: &Own<'_>) {
        match node {
            Node::Print { .. } => self.prints = true,
            Node::Call { callee, args, .. } => {
                // A store into memory that the function made is no print: the next run of
                // the call makes its own.
                let outside = || !args.first().is_some_and(|a| is_made(a, &own.memory));
                self.prints |= callee.starts_with("__mind_store") && outside();
                let given = args.iter().any(|a| own.outside(a));
                self.calls.push(Called {
                    name: callee,
                    method: false,
                    given,
                });
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                self.alters |= CHANGING.contains(&method.as_str()) && own.outside(receiver);
                let given = own.outside(receiver) || args.iter().any(|a| own.outside(a));
                self.calls.push(Called {
                    name: method,
                    method: true,
                    given,
                });
            }
            Node::FieldAssign { receiver, .. } => self.alters |= own.outside(receiver),
            Node::IndexAssign { receiver, .. } => {
                let copy = matches!(&**receiver, Node::Lit(Literal::Ident(n), _)
                    if own.copies.contains(n.as_str()));
                self.alters |= !copy && own.outside(receiver);
            }
            _ => {}
        }
        node_children_ref(node)
            .into_iter()
            .for_each(|n| self.add(n, own));
    }
}

impl Own<'_> {
    /// Does `node` name a value, or a part of one, that is not made here?
    fn outside(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => !self.made.contains(name.as_str()),
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.outside(inner),
            Node::FieldAccess { receiver, .. } | Node::IndexAccess { receiver, .. } => {
                self.outside(receiver)
            }
            _ => false,
        }
    }
}

/// Each name that `node` or a node below it binds.
pub(super) fn bound<'m>(node: &'m Node, names: &mut BTreeSet<&'m str>) {
    match node {
        Node::Let { name, .. } => _ = names.insert(name),
        Node::LetTuple { names: parts, .. } => parts.iter().for_each(|n| _ = names.insert(n)),
        Node::For { var, .. } | Node::ForEach { var, .. } => _ = names.insert(var),
        Node::Match { arms, .. } => arms.iter().for_each(|a| pattern_names(&a.pattern, names)),
        Node::Closure(closure, _) => {
            closure
                .params
                .iter()
                .for_each(|p| _ = names.insert(&p.name));
            closure.body.iter().for_each(|n| bound(n, names));
        }
        _ => {}
    }
    node_children_ref(node)
        .into_iter()
        .for_each(|n| bound(n, names));
}

/// Each name that the pattern `part` binds.
pub(super) fn pattern_names<'m>(part: &'m Pattern, names: &mut BTreeSet<&'m str>) {
    match part {
        Pattern::Ident(name) => _ = names.insert(name),
        Pattern::Tuple(parts) => parts.iter().for_each(|p| pattern_names(p, names)),
        Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| pattern_names(p, names)),
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, p)| pattern_names(p, names))
        }
        _ => {}
    }
}
