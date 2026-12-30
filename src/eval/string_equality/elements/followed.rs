// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which record of another layout surely loses a value. The lines of a function are followed from
//! the first one on, as far as they surely run, with each record that the source writes out: through
//! names, fields, tuples, lists, maps, variants and calls. A line that uses a field which the
//! declared type reads as another word turns the warning at the place of the record into a refusal.
//! What the source does not show is open, and an open value is no reason for a refusal.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::{FnDefData, Literal, Node, Pattern};
use crate::opt::fold::const_int;
use crate::type_checker::nerve_walk::{self, any};

use super::super::RefusedKind;
use super::super::facts::{Bound, Decls, Env, Fact, fn_key};
use super::super::written_numbers::tail;
use super::written;

/// The start and the end of a value in the source.
type At = (usize, usize);
/// How deep calls are followed, and how many values one function may take.
const CALLS: usize = 5;
const STEPS: usize = 20_000;

fn at(node: &Node) -> At {
    (node.span().start(), node.span().end())
}

/// A record that the source writes out, and the warned places that it came through.
struct Record<'a> {
    name: String,
    literal: &'a Node,
    fields: Vec<(&'a str, Value<'a>)>,
    env: Env,
    /// A line has stored a field: the literal does not say what it holds.
    changed: bool,
}

#[derive(Clone)]
enum Value<'a> {
    /// Not known, or no record.
    Open,
    /// A word that was read as another one of the record that came through these places.
    Lost(Vec<At>),
    Record(Rc<Record<'a>>, Vec<At>),
    /// The parts of a tuple or a list; `true`: of a list literal, in which a build reads `v[0].x`
    /// by the record that is written there.
    Parts(Vec<Value<'a>>, bool),
    /// The entries of a map with written keys.
    Keyed(Vec<(i64, Value<'a>)>),
    /// A variant by its bare name, with its parts.
    Variant(&'a str, Vec<Value<'a>>),
}

impl Value<'_> {
    /// The value behind the warned place `place`.
    fn through(self, place: At) -> Self {
        let all = |parts: Vec<Self>| parts.into_iter().map(|v| v.through(place)).collect();
        match self {
            Value::Record(record, mut places) => {
                places.push(place);
                Value::Record(record, places)
            }
            Value::Parts(parts, literal) => Value::Parts(all(parts), literal),
            Value::Variant(name, parts) => Value::Variant(name, all(parts)),
            Value::Keyed(parts) => {
                let entries = parts.into_iter();
                Value::Keyed(entries.map(|(k, v)| (k, v.through(place))).collect())
            }
            value => value,
        }
    }
}

type Typed<'a> = (Value<'a>, Fact);
type Scope<'a> = BTreeMap<&'a str, Typed<'a>>;

const OPEN: Typed<'static> = (Value::Open, Fact::Unknown);

struct Follow<'a> {
    decls: &'a Decls,
    warned: &'a BTreeSet<At>,
    /// The functions of the module by name; `None` for two of one name.
    functions: BTreeMap<&'a str, Option<&'a FnDefData>>,
    /// The other modules of the project, with their names.
    modules: Vec<(&'a str, &'a [Node])>,
    /// The lines are those of another module: its types have other names here, and its places are no
    /// places of this file.
    far: bool,
    lost: BTreeSet<At>,
    calls: usize,
    steps: usize,
    /// What follows may not run.
    stopped: bool,
}

/// Can `node` leave the function or the loop around it?
fn leaves(node: &Node) -> bool {
    any(node, &|node| {
        matches!(
            node,
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. }
        )
    })
}

/// Does `node` store into a record or a collection, or call something that may?
fn stores(node: &Node) -> bool {
    any(node, &|node| {
        matches!(
            node,
            Node::FieldAssign { .. }
                | Node::IndexAssign { .. }
                | Node::MethodCall { .. }
                | Node::Call { .. }
        )
    })
}

/// The bare name of the variant `path`.
fn variant(path: &str) -> &str {
    path.rsplit([':', '.']).next().unwrap_or(path)
}

impl<'a> Follow<'a> {
    fn env(scope: &Scope<'a>) -> Env {
        let bound = |fact: &Fact| Bound {
            fact: fact.clone(),
            site: None,
            shape: None,
        };
        let names = scope.iter();
        Rc::new(
            names
                .map(|(name, (_, fact))| (name.to_string(), bound(fact)))
                .collect(),
        )
    }

    /// A line uses `value`.
    fn used(&mut self, value: Typed<'a>) {
        if let Value::Lost(places) = value.0 {
            self.lost.extend(places);
        }
    }

    /// Another name may write into the same record: forget what each name holds.
    fn forget(scope: &mut Scope<'a>) {
        scope
            .values_mut()
            .for_each(|(value, _)| *value = Value::Open);
    }

    /// `node` may run or not: forget what it can change, and stop where it can leave.
    fn perhaps(&mut self, node: &Node, scope: &mut Scope<'a>) {
        self.stopped |= leaves(node);
        if stores(node) {
            Self::forget(scope);
        }
        nerve_walk::walk(node, &mut |node| {
            if let Node::Assign { name, .. } = node {
                if let Some((value, _)) = scope.get_mut(name.as_str()) {
                    *value = Value::Open;
                }
            }
        });
    }

    /// The field `field` of `value`, which stands where `fact` is declared.
    fn field(&self, (value, fact): Typed<'a>, field: &str) -> Typed<'a> {
        let index = field.parse::<usize>().ok();
        let (value, declared) = match (value, &fact) {
            (Value::Parts(mut parts, _), Fact::Tuple(facts, _)) => {
                let index = index.filter(|at| *at < parts.len() && *at < facts.len());
                let part = index.map(|at| (parts.swap_remove(at), facts[at].clone()));
                return part.unwrap_or(OPEN);
            }
            (value, Fact::Record(declared)) => (value, declared),
            _ => return OPEN,
        };
        let ty = self.decls.written_field_fact(declared, field);
        let ty = ty.unwrap_or(Fact::Unknown);
        let Value::Record(record, places) = value else {
            return (Value::Open, ty);
        };
        let pair = (declared.as_str(), record.name.as_str());
        let own = declared == &record.name;
        if !own && record.changed {
            return (Value::Open, ty);
        }
        if !own && (self.decls).misreads(pair, &[field], record.literal, &record.env) {
            return (Value::Lost(places), ty);
        }
        let there = match own {
            true => Some(field.to_string()),
            false => self.decls.field_there(pair, field),
        };
        let part = record
            .fields
            .iter()
            .find(|(name, _)| Some(*name) == there.as_deref());
        let part = part.map_or(Value::Open, |(_, part)| part.clone());
        // The parts of a record came through the places of the record.
        let part = places.iter().fold(part, |part, place| part.through(*place));
        (part, ty)
    }

    /// The element of `list` at the written index or key `key`.
    fn element(&self, (list, fact): Typed<'a>, key: Option<i64>) -> Typed<'a> {
        let ty = match fact {
            Fact::Elems(of, _) | Fact::Vec(of) | Fact::Map(of, _) => *of,
            _ => Fact::Unknown,
        };
        let found = key.and_then(|key| match list {
            Value::Parts(parts, _) => parts.into_iter().nth(usize::try_from(key).ok()?),
            Value::Keyed(entries) => entries.into_iter().find(|(k, _)| *k == key).map(|(_, v)| v),
            _ => None,
        });
        (found.unwrap_or(Value::Open), ty)
    }

    fn eval(&mut self, node: &'a Node, scope: &mut Scope<'a>) -> Typed<'a> {
        self.steps += 1;
        self.stopped |= self.steps > STEPS;
        if self.stopped {
            return OPEN;
        }
        let (value, fact) = self.value(node, scope);
        match !self.far && self.warned.contains(&at(node)) {
            true => (value.through(at(node)), fact),
            false => (value, fact),
        }
    }

    /// The values of `nodes`; one that was misread is used.
    fn all(&mut self, nodes: &'a [Node], scope: &mut Scope<'a>) -> Vec<Typed<'a>> {
        let mut found = Vec::with_capacity(nodes.len());
        for node in nodes {
            let value = self.eval(node, scope);
            self.used(value.clone());
            found.push(value);
        }
        found
    }

    fn parts(&mut self, nodes: &'a [Node], scope: &mut Scope<'a>) -> (Vec<Value<'a>>, Vec<Fact>) {
        self.all(nodes, scope).into_iter().unzip()
    }

    fn value(&mut self, node: &'a Node, scope: &mut Scope<'a>) -> Typed<'a> {
        match node {
            Node::Lit(Literal::Ident(name), _) => scope.get(name.as_str()).cloned().unwrap_or(OPEN),
            Node::Lit(..) => OPEN,
            Node::Paren(inner, _) => self.eval(inner, scope),
            Node::StructLit { name, fields, .. } => {
                let env = Self::env(scope);
                let mut all = Vec::with_capacity(fields.len());
                for field in fields {
                    let value = self.eval(&field.value, scope);
                    self.used(value.clone());
                    all.push((field.name.as_str(), value.0));
                }
                let name = self.decls.literal_struct(name).filter(|_| !self.far);
                let Some(name) = name else {
                    return OPEN;
                };
                let record = Record {
                    name: name.clone(),
                    literal: node,
                    fields: all,
                    env,
                    changed: false,
                };
                (
                    Value::Record(Rc::new(record), Vec::new()),
                    Fact::Record(name),
                )
            }
            Node::Tuple { elements, .. } => {
                let (values, facts) = self.parts(elements, scope);
                (Value::Parts(values, false), Fact::tuple(facts.into_iter()))
            }
            Node::ArrayLit { elements, .. } => {
                let (values, facts) = self.parts(elements, scope);
                let of = facts.into_iter().next().unwrap_or(Fact::Unknown);
                (Value::Parts(values, true), Fact::Vec(Box::new(of)))
            }
            Node::MapLit { entries, .. } => {
                let mut all = Vec::new();
                for (key, value) in entries {
                    let value = self.eval(value, scope);
                    self.used(value.clone());
                    all.extend(const_int(key).map(|key| (key, value.0)));
                }
                let known = all.len() == entries.len();
                (
                    if known {
                        Value::Keyed(all)
                    } else {
                        Value::Open
                    },
                    Fact::Unknown,
                )
            }
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let of = self.eval(receiver, scope);
                let (value, ty) = self.field(of, field);
                let list = match written(receiver) {
                    Node::IndexAccess { receiver: list, .. } => self.eval(list, scope).0,
                    _ => Value::Open,
                };
                match list {
                    Value::Parts(_, true) => (Value::Open, ty),
                    _ => (value, ty),
                }
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let of = self.eval(receiver, scope);
                let key = self.eval(index, scope);
                self.used(key);
                self.element(of, const_int(index))
            }
            Node::Ref { inner, .. } => self.eval(inner, scope),
            Node::Call { callee, args, .. } => self.call(callee, args, scope),
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => self.method((receiver, method), args, scope),
            Node::Match {
                scrutinee, arms, ..
            } => {
                let of = self.eval(scrutinee, scope);
                self.used(of.clone());
                if let (Value::Variant(name, parts), fact) = of {
                    let arm = arms.iter().find(|arm| match &arm.pattern {
                        Pattern::EnumVariant { path, .. } => variant(path) == name,
                        _ => true,
                    });
                    if let Some(arm) = arm.filter(|arm| arm.guard.is_none()) {
                        if let Pattern::EnumVariant { path, args } = &arm.pattern {
                            let mut inner = scope.clone();
                            let known = !self.far || matches!(fact, Fact::Sum(..));
                            let facts = known.then(|| self.decls.parts_of(path, &fact));
                            let facts = facts.unwrap_or_default();
                            for (index, (part, value)) in args.iter().zip(parts).enumerate() {
                                if let Pattern::Ident(name) = part {
                                    let ty = facts.get(index).cloned();
                                    inner.insert(name, (value, ty.unwrap_or(Fact::Unknown)));
                                }
                            }
                            let value = self.eval(&arm.body, &mut inner);
                            self.perhaps(&arm.body, scope);
                            return value;
                        }
                    }
                }
                arms.iter().for_each(|arm| self.perhaps(&arm.body, scope));
                OPEN
            }
            Node::If { cond, .. } => {
                let value = self.eval(cond, scope);
                self.used(value);
                self.perhaps(node, scope);
                OPEN
            }
            Node::Block { stmts, .. } => self.lines(stmts, scope).unwrap_or(OPEN),
            Node::As { expr: of, .. }
            | Node::Neg { operand: of, .. }
            | Node::Not { operand: of, .. }
            | Node::BitNot { operand: of, .. } => {
                let value = self.eval(of, scope);
                self.used(value);
                OPEN
            }
            Node::Binary { left, right, .. } => {
                for side in [left, right] {
                    let value = self.eval(side, scope);
                    self.used(value);
                }
                OPEN
            }
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, right, .. } => {
                for side in [left, right] {
                    let value = self.eval(side, scope);
                    self.used(value);
                }
                OPEN
            }
            Node::Logical { left, right, .. } => {
                let value = self.eval(left, scope);
                self.used(value);
                self.perhaps(right, scope);
                OPEN
            }
            Node::Print { args, .. } => {
                self.all(args, scope);
                OPEN
            }
            node => {
                self.perhaps(node, scope);
                Self::forget(scope);
                OPEN
            }
        }
    }

    fn method(
        &mut self,
        (receiver, method): (&'a Node, &str),
        args: &'a [Node],
        scope: &mut Scope<'a>,
    ) -> Typed<'a> {
        let of = self.eval(receiver, scope);
        let mut given = self.all(args, scope);
        let name = match written(receiver) {
            Node::Lit(Literal::Ident(name), _) => Some(name.as_str()),
            _ => None,
        };
        let written_type = name.filter(|name| !scope.contains_key(name));
        let owner = match (&of.1, written_type) {
            (Fact::Record(owner), _) => Some(owner.as_str()),
            (_, name) => name,
        };
        let own = owner.map(|owner| format!("{}_{method}", variant(owner).to_lowercase()));
        let own = own.filter(|_| !self.far);
        let own = own.and_then(|own| self.functions.get(own.as_str()).copied().flatten());
        if let Some(function) = own {
            if written_type.is_none() {
                given.insert(0, of);
            }
            let types = function.params.iter();
            let types = types
                .map(|param| self.decls.typed_fact(&param.ty))
                .collect();
            return self.enter((function, types, false), given, scope);
        }
        match (method, args, of.0) {
            ("get", [key], list) => return self.element((list, of.1), const_int(key)),
            ("get_or", [key, _], Value::Keyed(entries)) if const_int(key).is_some() => {
                let known = entries.iter().any(|(k, _)| Some(*k) == const_int(key));
                let (value, ty) = self.element((Value::Keyed(entries), of.1), const_int(key));
                let other = given
                    .into_iter()
                    .nth(1)
                    .map_or(Value::Open, |(other, _)| other);
                return (if known { value } else { other }, ty);
            }
            ("push", [_], Value::Parts(mut parts, _)) => {
                parts.extend(given.into_iter().map(|(value, _)| value));
                Self::forget(scope);
                if let Some(held) = name.and_then(|name| scope.get_mut(name)) {
                    held.0 = Value::Parts(parts, false);
                }
            }
            ("insert", [key, _], Value::Keyed(mut entries)) if const_int(key).is_some() => {
                let key = const_int(key).unwrap_or_default();
                entries.retain(|(k, _)| *k != key);
                entries.extend(given.into_iter().nth(1).map(|(value, _)| (key, value)));
                Self::forget(scope);
                if let Some(held) = name.and_then(|name| scope.get_mut(name)) {
                    held.0 = Value::Keyed(entries);
                }
            }
            ("len" | "length", [], _) => {}
            _ => Self::forget(scope),
        }
        OPEN
    }

    fn call(&mut self, callee: &'a str, args: &'a [Node], scope: &mut Scope<'a>) -> Typed<'a> {
        let given = self.all(args, scope);
        if self.decls.builtin_variant(callee).is_some() || self.decls.is_variant(callee) {
            let values = given.into_iter().map(|(value, _)| value).collect();
            return (Value::Variant(variant(callee), values), Fact::Unknown);
        }
        // A name of another module means what it means there.
        if self.far {
            Self::forget(scope);
            return OPEN;
        }
        if let Some(function) = self.functions.get(fn_key(callee)).copied().flatten() {
            let types = function.params.iter();
            let types = types
                .map(|param| self.decls.typed_fact(&param.ty))
                .collect();
            return self.enter((function, types, false), given, scope);
        }
        match self.elsewhere(callee) {
            Some((function, types)) => self.enter((function, types, true), given, scope),
            None => {
                Self::forget(scope);
                OPEN
            }
        }
    }

    /// The function `callee` of another module, with the types of its parameters as they are here.
    fn elsewhere(&self, callee: &str) -> Option<(&'a FnDefData, Vec<Fact>)> {
        let name = tail(callee);
        let known = self.decls.project_fns.get(name).cloned().flatten();
        // A check of a folder has no list of the functions of its files.
        let types = known.or_else(|| self.decls.opaque_types(callee))?;
        let types = types.iter().map(|ty| self.decls.typed_fact(ty)).collect();
        let written = callee.strip_suffix(name)?.strip_suffix('.');
        #[cfg(feature = "cross-module-imports")]
        let owner = crate::project::active_module_table::lookup_visible_fn_owned(
            super::super::segments::entry_owner().as_deref(),
            name,
        )
        .and_then(|(module, _)| module);
        #[cfg(not(feature = "cross-module-imports"))]
        let owner: Option<String> = None;
        let modules = self.modules.iter().filter(|(path, _)| match written {
            Some(module) => variant(path) == variant(module),
            None => owner.as_deref() == Some(*path),
        });
        let mut all = modules.flat_map(|(_, items)| {
            items.iter().filter_map(|item| match item {
                Node::FnDef(fd, _) if fn_key(&fd.name) == name => Some(&**fd),
                _ => None,
            })
        });
        let function = all.next().filter(|_| all.next().is_none())?;
        Some((function, types))
    }

    /// Follow a call of `function`, whose parameters have the types `types`.
    fn enter(
        &mut self,
        (function, types, far): (&'a FnDefData, Vec<Fact>, bool),
        given: Vec<Typed<'a>>,
        scope: &mut Scope<'a>,
    ) -> Typed<'a> {
        if self.calls >= CALLS {
            Self::forget(scope);
            return OPEN;
        }
        let mut inner = Scope::new();
        let params = function.params.iter().zip(types).zip(given);
        for ((param, ty), (value, _)) in params {
            inner.insert(&param.name, (value, ty));
        }
        let outer = std::mem::replace(&mut self.far, far);
        self.calls += 1;
        let found = self.lines(&function.body, &mut inner);
        self.calls -= 1;
        self.far = outer;
        // The call itself has run: only the lines behind a `return` of the function have not.
        self.stopped = false;
        if function.body.iter().any(stores) {
            Self::forget(scope);
        }
        let ty = function.ret_type.as_ref().filter(|_| !far);
        let ty = ty.map_or(Fact::Unknown, |ty| self.decls.typed_fact(ty));
        (found.map_or(Value::Open, |(value, _)| value), ty)
    }

    /// The lines of a body one after the other, and the value that it surely gives.
    fn lines(&mut self, body: &'a [Node], scope: &mut Scope<'a>) -> Option<Typed<'a>> {
        for (index, line) in body.iter().enumerate() {
            match line {
                Node::Let {
                    name, ann, value, ..
                } => {
                    let (value, fact) = self.eval(value, scope);
                    let ty = ann.as_ref().filter(|_| !self.far);
                    let ty = ty.map(|ty| self.decls.typed_fact(ty));
                    scope.insert(name, (value, ty.unwrap_or(fact)));
                }
                Node::LetTuple { names, value, .. } => {
                    let of = self.eval(value, scope);
                    for (index, name) in names.iter().enumerate() {
                        let part = self.field(of.clone(), &index.to_string());
                        scope.insert(name, part);
                    }
                }
                Node::Assign { name, value, .. } => {
                    let (value, fact) = self.eval(value, scope);
                    let held = scope.entry(name).or_insert((Value::Open, fact));
                    held.0 = value;
                }
                Node::FieldAssign {
                    receiver,
                    field,
                    value,
                    ..
                } => {
                    let value = self.eval(value, scope);
                    self.used(value.clone());
                    let of = self.eval(receiver, scope);
                    Self::forget(scope);
                    self.store((receiver, field), of, value.0, scope);
                }
                Node::IndexAssign {
                    receiver,
                    index,
                    value,
                    ..
                } => {
                    let value = self.eval(value, scope);
                    self.used(value.clone());
                    let of = self.eval(receiver, scope);
                    Self::forget(scope);
                    let key = const_int(index).and_then(|key| usize::try_from(key).ok());
                    if let (Node::Lit(Literal::Ident(name), _), Value::Parts(mut parts, _)) =
                        (written(receiver), of.0)
                    {
                        let slot = key.and_then(|key| parts.get_mut(key));
                        if let (Some(slot), Some(held)) = (slot, scope.get_mut(name.as_str())) {
                            *slot = value.0;
                            held.0 = Value::Parts(parts, false);
                        }
                    }
                }
                Node::Return { value, .. } => {
                    let value = value.as_ref().map(|value| self.eval(value, scope));
                    let value = value.unwrap_or(OPEN);
                    self.used(value.clone());
                    self.stopped = true;
                    return Some(value);
                }
                Node::ForEach {
                    var,
                    collection,
                    body,
                    ..
                } => {
                    let list = self.eval(collection, scope);
                    let count = match &list.0 {
                        Value::Parts(parts, _) if !leaves(line) => parts.len().min(8),
                        _ => 0,
                    };
                    let mut inner = scope.clone();
                    for key in 0..count {
                        let element = self.element(list.clone(), i64::try_from(key).ok());
                        inner.insert(var, element);
                        self.lines(body, &mut inner);
                    }
                    self.perhaps(line, scope);
                }
                Node::Assert { cond, .. } => {
                    let value = self.eval(cond, scope);
                    self.used(value);
                }
                Node::FnDef(..) => {}
                line => {
                    let value = self.eval(line, scope);
                    if index + 1 == body.len() && !self.stopped {
                        self.used(value.clone());
                        return Some(value);
                    }
                }
            }
            if self.stopped {
                return None;
            }
        }
        None
    }

    /// `receiver.field = value` for a name that holds the record `of` itself.
    fn store(
        &self,
        (receiver, field): (&'a Node, &'a str),
        of: Typed<'a>,
        value: Value<'a>,
        scope: &mut Scope<'a>,
    ) {
        let (Node::Lit(Literal::Ident(name), _), Value::Record(record, places)) =
            (written(receiver), of.0)
        else {
            return;
        };
        if of.1 != Fact::Record(record.name.clone()) {
            return;
        }
        let others = record.fields.iter().filter(|(name, _)| *name != field);
        let fields = others.cloned().chain([(field, value)]).collect();
        let record = Record {
            name: record.name.clone(),
            literal: record.literal,
            fields,
            env: record.env.clone(),
            changed: true,
        };
        if let Some(held) = scope.get_mut(name.as_str()) {
            held.0 = Value::Record(Rc::new(record), places);
        }
    }
}

impl Decls {
    /// The field of the record `b` that lies where the record `a` has its field `field`.
    fn field_there(&self, (a, b): (&str, &str), field: &str) -> Option<String> {
        let (x, y) = self.layout(a).zip(self.layout(b))?;
        let index = x.iter().position(|(name, _)| name == field)?;
        let there = self.read_for(&x, &y, index)?;
        Some(y[there].0.clone())
    }

    /// The declared types of the parts of the variant `path` of a value of the type `of`.
    fn parts_of(&self, path: &str, of: &Fact) -> Vec<Fact> {
        match (of, variant(path)) {
            (Fact::Sum(ok, _, _), "Some" | "Ok") => vec![(**ok).clone()],
            (Fact::Sum(_, err, _), "Err") => vec![(**err).clone()],
            _ => {
                let payload = self.variant_payload(path);
                let types = payload.map(|payload| payload.types).unwrap_or_default();
                types.iter().map(|ty| self.typed_fact(ty)).collect()
            }
        }
    }

    /// Refuse each warned record of `runs`, the statements of the module, that surely loses a value.
    pub(in super::super) fn settle_followed(&self, runs: &[&[Node]]) {
        let later = |kind| matches!(kind, RefusedKind::ReadAs(false) | RefusedKind::TypeLater);
        let warned: BTreeSet<At> = {
            let all = self.misplaced.borrow();
            let warned = all.iter().filter(|(_, found)| later(found.kind));
            warned.map(|(at, _)| *at).collect()
        };
        if warned.is_empty() {
            return;
        }
        let mut functions: BTreeMap<&str, Option<&FnDefData>> = BTreeMap::new();
        let mut roots: Vec<&FnDefData> = Vec::new();
        for item in runs.iter().flat_map(|run| run.iter()) {
            nerve_walk::walk(item, &mut |node| {
                if let Node::FnDef(fd, _) = node {
                    let one = functions.entry(fn_key(&fd.name));
                    one.and_modify(|fd| *fd = None).or_insert(Some(fd));
                    roots.push(fd);
                }
            });
        }
        #[cfg(feature = "cross-module-imports")]
        let project = crate::ir::with_global_enums(|g| g.string_project.clone());
        #[cfg(feature = "cross-module-imports")]
        let modules = (project.iter().flat_map(|project| &project.modules))
            .map(|(name, module)| (name.as_str(), module.items.as_slice()))
            .collect();
        #[cfg(not(feature = "cross-module-imports"))]
        let modules = Vec::new();
        let mut follow = Follow {
            decls: self,
            warned: &warned,
            functions,
            modules,
            far: false,
            lost: BTreeSet::new(),
            calls: 0,
            steps: 0,
            stopped: false,
        };
        for root in roots {
            let mut scope = Scope::new();
            for param in &root.params {
                scope.insert(&param.name, (Value::Open, self.typed_fact(&param.ty)));
            }
            (follow.steps, follow.stopped) = (0, false);
            follow.lines(&root.body, &mut scope);
        }
        let mut misplaced = self.misplaced.borrow_mut();
        for place in follow.lost {
            if let Some(found) = misplaced.get_mut(&place) {
                found.kind = match found.kind {
                    RefusedKind::TypeLater => RefusedKind::Type,
                    _ => RefusedKind::Place(false),
                };
            }
        }
    }
}
