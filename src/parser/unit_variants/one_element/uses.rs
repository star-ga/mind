// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the names in scope are, and what the statements behind `let s = { a };` take `s` as.

use super::names::{Flow, NAMED, Names, PAYLOADS, hide, in_arm, too_many};
use super::types::{Kind, Want};
use super::{Walk, bare, is_literal, without_parens};
use crate::ast::{ClosureData, Node, TypeAnn};
use crate::eval::closures::node_children_ref;

/// Methods that a set has.
const OF_A_SET: [&str; 6] = ["add", "contains", "insert", "is_empty", "len", "remove"];

/// What the statements take the value as.
pub(super) struct Found {
    pub(super) wants: Vec<Want>,
    /// What a method of a set says of its receiver: a number has none of them.
    method: Want,
    /// The names of the file that hold the value. Each function sees them.
    file: Names,
    /// There are more names than are followed.
    lost: bool,
}

impl Found {
    /// `number`: the value in the braces is a number.
    pub(super) fn new(number: bool, file: Names) -> Self {
        Found {
            wants: Vec::new(),
            method: if number {
                Want::Type(TypeAnn::Named("set".to_string()))
            } else {
                Want::Unknown
            },
            file,
            lost: false,
        }
    }
}

impl Walk<'_> {
    /// The value of a `let` without a written type, or a part `t.i` of it, at the place that the
    /// statements behind it take `name` as. Gives the type of the value.
    pub(super) fn bound(
        &mut self,
        name: &str,
        value: &mut Node,
        rest: &[Node],
        want: &Want,
    ) -> Want {
        // `Some` of the prelude: the file does not tell what its payload is.
        let payload = self.argument(bare(value), 0, &Want::Unknown) == Want::Unknown;
        match without_parens(value) {
            Node::Tuple { elements, .. } => {
                for (i, part) in elements.iter_mut().enumerate() {
                    self.bound(&format!("{name}.{i}"), part, rest, want);
                }
            }
            Node::Call { callee, args, .. } if payload && PAYLOADS.contains(&callee.as_str()) => {
                for part in args {
                    self.bound(&format!("{name}.{callee}"), part, rest, want);
                }
            }
            value => {
                let used = match self.gives_one(value) {
                    true => self.used_as(name, self.is_number(value), rest, want),
                    // Another function can take an element as a set.
                    false if is_literal(value) => Want::Unknown,
                    false => Want::Value,
                };
                self.node(value, &used);
                if self.types.kind(&used) == Kind::Set {
                    return used;
                }
            }
        }
        self.type_of(value)
    }

    /// Is `node` a `{ a }`, or a form that can end in one, also through a name in it?
    pub(super) fn gives_one(&self, node: &Node) -> bool {
        let source = |node: &Node| self.is_one(node);
        Flow { source: &source }.holds(&[], node)
    }

    /// `let name = { a };` has no written type: what do the statements behind it take `name` as,
    /// and each name that it is handed on to? `number`: `a` is a number.
    fn used_as(&mut self, name: &str, number: bool, rest: &[Node], want: &Want) -> Want {
        let names = [name.to_string()];
        // The new name hides an outer one.
        let root = name.split('.').next().unwrap_or(name).to_string();
        self.locals.push((root, Want::Unknown));
        let mut found = Found::new(number, Names::new());
        let names = self.uses(&names, &rest.iter().collect::<Vec<_>>(), &mut found);
        if let Some(last) = rest.last() {
            self.place(&names, last, want, &mut found);
        }
        self.locals.pop();
        self.used(&found)
    }

    pub(super) fn used(&self, found: &Found) -> Want {
        let is = |kind| found.wants.iter().find(|w| self.types.kind(w) == kind);
        match (is(Kind::Set), is(Kind::Block), is(Kind::Unknown)) {
            _ if found.lost => Want::Unknown,
            (Some(set), None, _) => set.clone(),
            (None, _, None) => Want::Value,
            _ => Want::Unknown,
        }
    }

    /// `nodes` stand in this order in one scope. The names that hold the value behind them.
    pub(super) fn uses(&mut self, names: &[String], nodes: &[&Node], found: &mut Found) -> Names {
        let scope = self.locals.len();
        let mut names = names.to_vec();
        for node in nodes.iter().copied() {
            self.taken(&names, node, found);
            match node {
                Node::If {
                    cond,
                    then_branch,
                    else_branch,
                    ..
                } => {
                    self.uses(&names, &[&**cond], found);
                    self.uses(&names, &then_branch.iter().collect::<Vec<_>>(), found);
                    let other = else_branch.iter().flatten().collect::<Vec<_>>();
                    self.uses(&names, &other, found);
                }
                Node::Match {
                    scrutinee, arms, ..
                } => {
                    self.uses(&names, &[&**scrutinee], found);
                    let held = NAMED.held(&names, scrutinee);
                    for arm in arms {
                        let inner = in_arm(&names, &held, &arm.pattern);
                        let outside = self.locals.len();
                        self.bind(&arm.pattern);
                        if let Some(guard) = &arm.guard {
                            self.uses(&inner, &[guard], found);
                        }
                        self.uses(&inner, &[&arm.body], found);
                        self.locals.truncate(outside);
                    }
                }
                Node::For {
                    var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    self.uses(&names, &[&**start, &**end], found);
                    self.in_loop(&names, var, body, found);
                }
                Node::ForEach {
                    var,
                    collection,
                    body,
                    ..
                } => {
                    self.uses(&names, &[&**collection], found);
                    self.in_loop(&names, var, body, found);
                }
                Node::Closure(closure, _) => self.in_closure(&names, closure, found),
                // A function does not see the names around it, but a constant of the file.
                Node::FnDef(f, _) => {
                    let head = self.types.head(&f.type_params, &f.params, &f.ret_type);
                    self.in_body(found.file.clone(), head, &f.body, found);
                }
                Node::ImplBlock { methods, .. } => {
                    self.uses(&names, &methods.iter().collect::<Vec<_>>(), found);
                }
                node => {
                    self.uses(&names, &node_children_ref(node), found);
                }
            }
            NAMED.hand_on(&mut names, node);
            found.lost |= too_many(&names);
            self.declare(node);
        }
        self.locals.truncate(scope);
        names
    }

    fn in_loop(&mut self, names: &[String], var: &str, body: &[Node], found: &mut Found) {
        let mut names = names.to_vec();
        hide(&mut names, var);
        self.locals.push((var.to_string(), Want::Unknown));
        self.uses(&names, &body.iter().collect::<Vec<_>>(), found);
        self.locals.pop();
    }

    /// A closure sees the names that it captures, and the constants of the file.
    fn in_closure(&mut self, names: &[String], closure: &ClosureData, found: &mut Found) {
        let mut names = names.to_vec();
        names.retain(|held| {
            let root = held.split('.').next().unwrap_or(held);
            found.file.contains(held) || closure.captures.iter().any(|name| name == root)
        });
        let head = self.types.head(&[], &closure.params, &closure.ret_type);
        self.in_body(names, head, &closure.body, found);
    }

    fn in_body(
        &mut self,
        mut names: Names,
        (params, result): (Vec<(String, Want)>, Want),
        body: &[Node],
        found: &mut Found,
    ) {
        if names.is_empty() {
            return;
        }
        params.iter().for_each(|(name, _)| hide(&mut names, name));
        let scope = self.locals.len();
        self.locals.extend(params);
        let outer = std::mem::replace(&mut self.result, result.clone());
        let names = self.uses(&names, &body.iter().collect::<Vec<_>>(), found);
        if let Some(last) = body.last() {
            self.place(&names, last, &result, found);
        }
        self.result = outer;
        self.locals.truncate(scope);
    }

    /// The type of the name that the statement `node` binds. Braces that are not decided yet give
    /// none.
    fn declare(&mut self, node: &Node) {
        match node {
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                let own = match ann {
                    Some(ann) => self.types.written(ann),
                    None if self.gives_one(value) => Want::Unknown,
                    None => self.type_of(value),
                };
                self.locals.push((name.clone(), own));
            }
            Node::LetTuple { names, value, .. } => {
                let whole = self.type_of(value);
                let parts = names.iter().enumerate();
                let parts = parts.map(|(at, name)| (name.clone(), self.types.part(&whole, at)));
                self.locals.extend(parts.collect::<Vec<_>>());
            }
            _ => {}
        }
    }

    /// `node` stands at a place of type `want`: what do it and its parts take the value as?
    fn place(&self, names: &[String], node: &Node, want: &Want, found: &mut Found) {
        for (names, end) in NAMED.ways(names, node) {
            self.place_end(&names, end, want, found);
        }
    }

    fn place_end(&self, names: &[String], end: &Node, want: &Want, found: &mut Found) {
        match end {
            Node::Tuple { elements, .. } => {
                for (i, part) in elements.iter().enumerate() {
                    self.place(names, part, &self.types.part(want, i), found);
                }
            }
            // `let t = { s };`: a block, or a set of one value.
            one @ Node::SetLit { .. } if self.is_one(one) && *want == Want::Unknown => {}
            Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. } => {
                let inside = self.types.inside(want);
                elements
                    .iter()
                    .for_each(|e| self.place(names, e, &inside, found));
            }
            Node::MapLit { entries, .. } => {
                let (at, inside) = (self.types.key(want), self.types.inside(want));
                for (key, e) in entries {
                    self.place(names, key, &at, found);
                    self.place(names, e, &inside, found);
                }
            }
            // The place says what the payload is.
            Node::Call { callee, args, .. }
                if PAYLOADS.contains(&callee.as_str()) && *want != Want::Unknown =>
            {
                for (i, arg) in args.iter().enumerate() {
                    self.place(names, arg, &self.argument(end, i, want), found);
                }
            }
            end => {
                for part in NAMED.held(names, end) {
                    let steps = part.split('.').filter(|step| !step.is_empty());
                    let part = |want: Want, step| self.types.step(&want, step);
                    found.wants.push(steps.fold(want.clone(), part));
                }
            }
        }
    }

    /// The value of a `let` without a type. The uses of the new names count (`Flow::hand_on`),
    /// and a collection keeps the value.
    fn kept(&self, names: &[String], value: &Node, found: &mut Found) {
        for (names, end) in NAMED.ways(names, value) {
            match end {
                Node::Tuple { elements, .. } => {
                    elements
                        .iter()
                        .for_each(|part| self.kept(&names, part, found));
                }
                Node::ArrayLit { .. } | Node::SetLit { .. } | Node::MapLit { .. } => {
                    self.place_end(&names, end, &Want::Unknown, found);
                }
                _ => {}
            }
        }
    }

    /// The places of `node` itself. The nodes below it come later.
    fn taken(&self, names: &[String], node: &Node, found: &mut Found) {
        match node {
            Node::Call { args, .. } => {
                for (i, arg) in args.iter().enumerate() {
                    let want = self.argument(node, i, &Want::Unknown);
                    self.place(names, arg, &want, found);
                }
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let held = NAMED.held(names, receiver);
                if held.iter().any(String::is_empty) && OF_A_SET.contains(&method.as_str()) {
                    found.wants.push(found.method.clone());
                } else if !held.is_empty() {
                    found.wants.push(Want::Unknown);
                }
                for (i, arg) in args.iter().enumerate() {
                    self.place(names, arg, &self.method_argument(node, i), found);
                }
            }
            Node::StructLit {
                name: owner,
                fields,
                ..
            } => {
                for field in fields {
                    let want = self.types.field(Some(owner), &field.name);
                    self.place(names, &field.value, &want, found);
                }
            }
            Node::ForEach { collection, .. } => {
                self.place(names, collection, &Want::Unknown, found);
            }
            Node::Let {
                ann: Some(ann),
                value,
                ..
            }
            | Node::Const {
                ty: Some(ann),
                value,
                ..
            } => self.place(names, value, &self.types.written(ann), found),
            Node::Let { value, .. } | Node::Const { value, .. } | Node::LetTuple { value, .. } => {
                self.kept(names, value, found);
            }
            Node::Assign {
                name: to, value, ..
            } if !names.contains(to) => {
                self.place(names, value, &self.local(to), found);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => self.place(names, value, &self.field(receiver, field), found),
            Node::IndexAssign {
                receiver, value, ..
            } => {
                let want = self.types.element(&self.type_of(receiver));
                self.place(names, value, &want, found);
            }
            Node::Return {
                value: Some(value), ..
            } => self.place(names, value, &self.result, found),
            Node::As { expr, ty, .. } => self.place(names, expr, &self.types.written(ty), found),
            _ => {}
        }
    }
}
