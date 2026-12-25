// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The operands of `==` and `!=`, and the conditions, that the source shows to be built.
//!
//! A type is marked (`Contradicted::unfit`) when a place that declares an `Option`, a `Result` or a
//! tuple got another value, as the null handle `0`: a comparison by parts would read through it. An
//! operand that is built on every path is no such value, and it compares by parts all the same: a
//! constructor, a local that is bound to built values only, and a call of a function of the module
//! whose every result is one. The proof is of one `Kind` of record: a place may hold the record of
//! another type, and its parts stand elsewhere. What is not shown stays refused: a parameter, a
//! field, an element, a name of a pattern, a module binding, a function of another module or a
//! generic one.

use std::collections::BTreeSet;

use super::super::children_ref;
use super::super::elements::written;
use super::super::facts::{Decls, fn_key};
use super::super::sums::Variant;
use super::Shape;
use crate::ast::{BinOp, FnDefData, Literal, Node};

mod scan;
use scan::{Binds, Items, Seen, items};

/// The record that a built value is, as a comparison by parts reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in super::super) enum Kind {
    Option,
    Result,
    /// A tuple of so many parts.
    Tuple(usize),
}

struct Proof<'a, 'd> {
    decls: &'d Decls,
    /// The record that this round of the proof is about.
    kind: Kind,
    /// The functions of the module that are shown to give built values only.
    built: BTreeSet<&'a str>,
    /// The module-level bindings: such a name is no variant and no local.
    globals: BTreeSet<&'a str>,
}

impl Decls {
    /// Before a walk of `runs`: prove its built values when a type has a mark, which alone asks for
    /// them. The set holds addresses, so none of another run stays. Whether it was proven.
    pub(in super::super) fn prove_built(&mut self, runs: &[&[Node]]) -> bool {
        self.contradicted.built.clear();
        let marked = !self.contradicted.unfit.is_empty();
        if marked {
            self.contradicted.built = operands(self, runs);
        }
        marked
    }

    /// Are both operands built, so that the mark of their type does not reach this comparison?
    /// Only for values whose parts are no handles: a part is not followed.
    pub(in super::super) fn both_built(&self, left: &Node, right: &Node, shape: &Shape) -> bool {
        let scalar = |part: &Shape| matches!(part, Shape::Number(_) | Shape::Str | Shape::Enum(_));
        let (kind, flat) = match shape {
            Shape::Option(part) => (Kind::Option, scalar(part)),
            Shape::Result(ok, err) => (Kind::Result, scalar(ok) && scalar(err)),
            Shape::Tuple(parts) => (Kind::Tuple(parts.len()), parts.iter().all(scalar)),
            _ => return false,
        };
        flat && [left, right]
            .into_iter()
            .all(|node| self.shown_built(node, kind))
    }

    /// Is `node` a built record of the kind `kind`?
    fn shown_built(&self, node: &Node, kind: Kind) -> bool {
        let at = std::ptr::from_ref(node) as usize;
        self.contradicted.built.contains(&(at, kind))
    }

    /// Is `node` a built record of any kind? The null does not reach it.
    pub(in super::super) fn shown_record(&self, node: &Node) -> bool {
        let at = std::ptr::from_ref(node) as usize;
        let mut from = self.contradicted.built.range((at, Kind::Option)..);
        from.next().is_some_and(|&(found, _)| found == at)
    }
}

/// The addresses of the operands and conditions in the functions of `runs` that are built, each
/// with its kind.
fn operands(decls: &Decls, runs: &[&[Node]]) -> BTreeSet<(usize, Kind)> {
    let Items {
        functions,
        globals,
        foreign,
    } = items(runs);
    let (mut names, mut twice) = (BTreeSet::new(), BTreeSet::new());
    for fd in &functions {
        if !names.insert(fn_key(&fd.name)) {
            twice.insert(fn_key(&fd.name));
        }
    }
    let mut proof = Proof {
        decls,
        kind: Kind::Option,
        built: BTreeSet::new(),
        globals,
    };
    let mut seen = Seen::default();
    let bodies: Vec<_> = functions
        .iter()
        .map(|fd| (*fd, proof.bindings(fd, &mut seen)))
        .collect();
    // The name of an inner function may stand for it at a call, so it proves nothing.
    let one = functions.iter().map(|fd| (fd, fn_key(&fd.name)));
    let one: BTreeSet<&str> = one
        .filter(|(fd, name)| {
            let other = twice.contains(name) || foreign.contains(name);
            fd.type_params.is_empty() && !other && !seen.inner.contains(name)
        })
        .map(|(_, name)| name)
        .collect();
    let mut found = BTreeSet::new();
    let tuples = seen.lengths.iter().copied().map(Kind::Tuple);
    for kind in [Kind::Option, Kind::Result].into_iter().chain(tuples) {
        proof.kind = kind;
        proof.built = one.clone();
        proof.collect(&bodies, &mut found);
    }
    found
}

/// What the proof is asked about at `node`: the operands of `==` and `!=`, and the conditions.
fn asked(node: &Node) -> Vec<&Node> {
    match node {
        Node::Binary {
            op: BinOp::Eq | BinOp::Ne,
            left,
            right,
            ..
        } => vec![&**left, &**right],
        Node::If { cond, .. } | Node::While { cond, .. } | Node::Assert { cond, .. } => {
            vec![written(cond)]
        }
        Node::Match { arms, .. } => {
            let guards = arms.iter().filter_map(|arm| arm.guard.as_ref());
            guards.map(written).collect()
        }
        _ => Vec::new(),
    }
}

impl<'a> Proof<'a, '_> {
    /// Add the operands of `bodies` that are built records of `self.kind`.
    fn collect(
        &mut self,
        bodies: &[(&'a FnDefData, Binds<'a>)],
        found: &mut BTreeSet<(usize, Kind)>,
    ) {
        // The greatest set that holds: a function stays while each of its results is built.
        loop {
            let dropped: Vec<&str> = bodies
                .iter()
                .filter(|(fd, binds)| {
                    self.built.contains(fn_key(&fd.name)) && !self.gives_built(fd, binds)
                })
                .map(|(fd, _)| fn_key(&fd.name))
                .collect();
            if dropped.is_empty() {
                break;
            }
            for name in dropped {
                self.built.remove(name);
            }
        }
        for (fd, binds) in bodies {
            let locals = self.locals(binds);
            let mut pending: Vec<&Node> = fd.body.iter().collect();
            while let Some(node) = pending.pop() {
                for side in asked(node) {
                    if self.value(side, binds, &locals) {
                        found.insert((std::ptr::from_ref(side) as usize, self.kind));
                    }
                }
                pending.extend(children_ref(node));
            }
        }
    }
}

impl<'a> Proof<'a, '_> {
    /// The locals whose every value is built.
    fn locals(&self, binds: &Binds<'a>) -> BTreeSet<&'a str> {
        let mut good: BTreeSet<&'a str> = binds.keys().copied().collect();
        loop {
            let bad: Vec<&'a str> = good
                .iter()
                .copied()
                .filter(|name| match binds.get(name) {
                    Some(Some(values)) => !values.iter().all(|v| self.value(v, binds, &good)),
                    _ => true,
                })
                .collect();
            if bad.is_empty() {
                return good;
            }
            for name in bad {
                good.remove(name);
            }
        }
    }

    /// Is each value of `node` built?
    fn value(&self, node: &Node, binds: &Binds<'a>, locals: &BTreeSet<&'a str>) -> bool {
        let tail = |stmts: &[Node]| self.tail(stmts, binds, locals);
        match node {
            Node::Paren(inner, _) => self.value(inner, binds, locals),
            // A tuple of one runs as its element.
            Node::Tuple { elements, .. } => {
                elements.len() > 1
                    && self.kind == Kind::Tuple(elements.len())
                    && !elements.iter().any(|part| self.compound(part))
            }
            Node::Lit(Literal::Ident(name), _) => {
                let name = name.as_str();
                if self.globals.contains(name) || self.decls.project_consts.contains_key(name) {
                    false
                } else if binds.contains_key(name) {
                    locals.contains(name)
                } else {
                    let none = self.decls.builtin_variant(name) == Some(Variant::None);
                    none && self.kind == Kind::Option
                }
            }
            Node::Call { callee, args, span } => {
                let name = callee.as_str();
                // `lib.make()` is the call of `make` with its module in a table of the parser.
                let at = (span.start(), span.end());
                if binds.contains_key(name) || self.decls.qualifiers.contains_key(&at) {
                    false
                } else if let Some(variant) = self.constructor(name) {
                    let kind = match variant {
                        Variant::Some | Variant::None => Kind::Option,
                        Variant::Ok | Variant::Err => Kind::Result,
                    };
                    self.kind == kind && !args.iter().any(|part| self.compound(part))
                } else {
                    self.built.contains(fn_key(name))
                }
            }
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => tail(then_branch) && tail(other),
            Node::Match { arms, .. } => {
                !arms.is_empty() && arms.iter().all(|arm| tail(std::slice::from_ref(&arm.body)))
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => tail(stmts),
            _ => false,
        }
    }

    /// The built-in variant that a call of `name` builds.
    fn constructor(&self, name: &str) -> Option<Variant> {
        let function = self.decls.variant_fns.contains(name);
        self.decls.builtin_variant(name).filter(|_| !function)
    }

    /// Is `part` written as a record? A part of a flat shape is none.
    fn compound(&self, part: &Node) -> bool {
        match part {
            Node::Paren(inner, _) => self.compound(inner),
            Node::Tuple { elements, .. } => match elements.as_slice() {
                [one] => self.compound(one),
                _ => true,
            },
            Node::Lit(Literal::Ident(name), _) => {
                self.decls.builtin_variant(name) == Some(Variant::None)
            }
            Node::Call { callee, .. } => self.constructor(callee).is_some(),
            _ => false,
        }
    }

    /// Is the value of the statement list built? A `return` gives no value here; the results of a
    /// function are judged apart.
    fn tail(&self, stmts: &[Node], binds: &Binds<'a>, locals: &BTreeSet<&'a str>) -> bool {
        match stmts.last() {
            Some(Node::Return { .. }) => true,
            Some(last) => self.value(last, binds, locals),
            None => false,
        }
    }

    /// Is each result of `fd` built: each `return` and the end of the body?
    fn gives_built(&self, fd: &'a FnDefData, binds: &Binds<'a>) -> bool {
        let locals = self.locals(binds);
        let mut pending: Vec<&Node> = fd.body.iter().collect();
        while let Some(node) = pending.pop() {
            match node {
                Node::FnDef(..) | Node::Closure(..) => continue,
                Node::Return { value, .. } => {
                    let built = value.as_ref();
                    if !built.is_some_and(|v| self.value(v, binds, &locals)) {
                        return false;
                    }
                }
                _ => {}
            }
            pending.extend(children_ref(node));
        }
        self.tail(&fd.body, binds, &locals)
    }
}
