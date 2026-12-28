// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a text, a record, a tuple, an enum value with parts or a container that stands
//! where a number is written, when the program then gives out its address as a number.
//!
//! Such a value is an address: `let n: i64 = "12"; return n % 100;` in `main` differs from run
//! to run. The library keeps an address in an `i64` on purpose, computes with it and gives it
//! back to a function that reads it, so neither the place nor the arithmetic is refused here. The
//! value is followed through names, arithmetic, casts, the fields of a local record, the parts
//! of a tuple and the functions of the module, to the places where a number leaves the program
//! (see `leaves`). It is E2001 only on the straight line of `main` (see `certain_address`) and a
//! warning elsewhere; a parameter that its function also hands on or reads is not followed.
//!
//! The reverse form, an integer literal other than 0 (the null value) for one of those types, is
//! refused where the program reads it as an address.

use std::collections::{BTreeMap, BTreeSet};

use super::super::resolve::closure_names::is_environment;
use super::super::{diag_from_span, nerve_walk};
use crate::ast::{Literal, Module, Node, Span};
use crate::diagnostics::{Diagnostic, Severity, only_warns};
use crate::eval::callees::Callees;
use crate::eval::type_aliases::LocalTypeAliases;

mod calls;
mod facts;
mod leaves;
mod names;
mod sums;
mod values;
mod ways;
use facts::{Facts, Kind, Summary, name_of};
use values::{Handle, Val};

/// The names of the parts of a tuple that are followed.
const PARTS: [&str; 8] = ["0", "1", "2", "3", "4", "5", "6", "7"];

pub(super) fn check(
    module: &Module,
    (aliases, callees): (&LocalTypeAliases, &Callees),
    src: &str,
    file: Option<&str>,
    errors: &mut Vec<Diagnostic>,
) {
    let mut flow = Flow {
        facts: Facts::new(&module.items, aliases, callees),
        certain: crate::certain_address::certain(module),
        consts: BTreeMap::new(),
        widths: BTreeMap::new(),
        done: BTreeMap::new(),
        found: BTreeMap::new(),
        names: names::Names::default(),
        texted: BTreeMap::new(),
        asides: 0,
        ret: Kind::Open,
        in_main: false,
        now: Summary::default(),
    };
    for (name, ty, value) in std::mem::take(&mut flow.facts.consts) {
        if let Some(number) = sums::literal(value) {
            flow.widths.insert(name, number);
        }
        let val = flow.expr(value);
        let kind = ty.map_or(Kind::Open, |ty| flow.facts.kind(ty, &[]));
        let val = flow.place(kind, val).without_fields();
        flow.consts.insert(name, val);
    }
    for fd in flow.facts.callees_first() {
        let summary = flow.function(fd);
        flow.done.insert(&fd.name, summary);
    }
    let last = flow.stmts(&module.items);
    if !flow.facts.has_main() {
        flow.handed_out(&last);
    }
    for (span, message, code) in flow.found.into_values() {
        let mut found = diag_from_span(src, file, message, span, code);
        if only_warns(code) {
            found.severity = Severity::Warning;
        }
        errors.push(found);
    }
}

struct Flow<'a> {
    facts: Facts<'a>,
    /// Where an address that leaves is refused, not only warned of.
    certain: BTreeSet<usize>,
    consts: BTreeMap<&'a str, Val<'a>>,
    /// The constants that the source writes as a number.
    widths: BTreeMap<&'a str, i64>,
    done: BTreeMap<&'a str, Summary<'a>>,
    found: BTreeMap<usize, (Span, String, &'static str)>,
    /// The names in scope.
    names: names::Names<'a>,
    /// The elements that got a number with a text.
    texted: ways::Marks<'a>,
    /// How many runs of code that not every path takes are open.
    asides: u32,
    ret: Kind<'a>,
    in_main: bool,
    now: Summary<'a>,
}

impl<'a> Flow<'a> {
    fn children(&mut self, node: &'a Node) {
        nerve_walk::for_each_child(node, &mut |child| {
            let val = self.expr(child);
            self.used(&val);
        });
    }

    /// What the field `field` of the value `on` holds.
    fn member(&self, on: &Handle<'a>, field: &str) -> Val<'a> {
        let known = on.fields.iter().flatten().find(|(name, _)| *name == field);
        match (known, self.facts.field(on, field)) {
            (Some((_, val)), _) => val.clone(),
            (None, Kind::Handle(part)) => Val::Handle(part),
            (None, _) => Val::Other,
        }
    }

    /// The value of `node`, whose fields the program reads or writes in place.
    fn look(&mut self, node: &'a Node) -> Val<'a> {
        match name_of(node) {
            Some(name) => match self.names.get(name) {
                Some(slot) => slot.val.clone(),
                None => self.consts.get(name).cloned().unwrap_or(Val::Other),
            },
            None => self.expr(node),
        }
    }

    fn expr(&mut self, node: &'a Node) -> Val<'a> {
        let val = self.value(node);
        match (val, node) {
            (val, Node::If { .. } | Node::Match { .. } | Node::Block { .. }) => val,
            (Val::Handle(handle), _) => Val::Handle(Handle {
                span: node.span(),
                ..handle
            }),
            (val, _) => val,
        }
    }

    fn value(&mut self, node: &'a Node) -> Val<'a> {
        match node {
            Node::Lit(Literal::Str(_), _) => return Val::Handle(Handle::new(facts::TEXT)),
            Node::Lit(Literal::Int(n), span) if *n != 0 => return Val::Literal(*span),
            Node::Lit(Literal::Int(_), _) => return Val::Plain,
            Node::Lit(Literal::Ident(name), _) => {
                // From here on another name can change the fields.
                let val = self.look(node).without_fields();
                if self.names.get(name).is_some_and(|slot| slot.val != val) {
                    if let Some(slot) = self.names.change(name) {
                        slot.val = val.clone();
                    }
                }
                return val;
            }
            Node::Paren(inner, _) => return self.expr(inner),
            Node::Neg { operand, .. } => return self.expr(operand).negated(),
            Node::As { expr, ty, .. } => {
                let val = self.expr(expr);
                if let Kind::Number = self.facts.kind(ty, &[]) {
                    return val.cast();
                }
                self.used(&val);
            }
            Node::Binary {
                op, left, right, ..
            } => return self.binary(op, left, right),
            Node::Call { callee, args, span } => {
                let vals = args.iter().map(|arg| self.expr(arg)).collect();
                return self.call(callee, *span, vals);
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => {
                let seen = if args.is_empty() {
                    self.look(receiver)
                } else {
                    self.expr(receiver)
                };
                // `q.name()` of a field that no method stands over is `q.name`.
                if let (true, Val::Handle(on)) = (args.is_empty(), &seen) {
                    if self.facts.reads_field(on, method) {
                        self.read(&seen);
                        return self.member(on, method);
                    }
                }
                // A name that a method is called on loses its fields, as at another use.
                let on = match name_of(receiver) {
                    Some(_) if args.is_empty() => self.expr(receiver),
                    _ => seen,
                };
                let vals: Vec<_> = args.iter().map(|arg| self.expr(arg)).collect();
                if let Some(fd) = self.facts.method_of(&on, method) {
                    return self.call_own(fd, std::iter::once(on).chain(vals));
                }
                self.read(&on);
                vals.iter().for_each(|val| self.used(val));
                if let (Some(name), [to, _], "set") =
                    (name_of(receiver), args.as_slice(), method.as_str())
                {
                    self.mark((name, sums::literal(to)), &vals[1]);
                }
            }
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let on = self.look(receiver);
                self.read(&on);
                if let Val::Handle(on) = on {
                    return self.member(&on, field);
                }
            }
            // A closure's record is no address: each read of the closure's name is E2037.
            Node::StructLit { .. } if is_environment(node) => self.children(node),
            Node::StructLit { name, fields, .. } => {
                let mut record = self.facts.record(name);
                record.fields = Some(Vec::new());
                for field in fields {
                    let val = self.expr(&field.value);
                    self.set_field(&mut record, &field.name, val);
                }
                return Val::Handle(record);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                let val = self.expr(value).kept();
                let on = self.look(receiver);
                self.read(&on);
                if let Val::Handle(mut record) = on {
                    self.set_field(&mut record, field, val);
                    if let Some(slot) = name_of(receiver).and_then(|name| self.names.change(name)) {
                        slot.val = Val::Handle(record);
                    }
                }
            }
            Node::Tuple { elements, .. } => {
                let mut tuple = Handle::new(facts::TUPLE);
                let mut parts = Vec::new();
                for (at, element) in elements.iter().enumerate() {
                    let val = self.expr(element);
                    self.used(&val);
                    let part = (PARTS.get(at), val.kept());
                    if let (Some(name), val @ (Val::Address(..) | Val::Maybe(_))) = part {
                        parts.push((*name, val));
                    }
                }
                tuple.fields = Some(parts);
                return Val::Handle(tuple);
            }
            Node::Let {
                name, ann, value, ..
            } => {
                let val = self.expr(value);
                let kind = match (ann, &val) {
                    (Some(ty), _) => self.facts.kind(ty, &[]),
                    (None, Val::Handle(handle)) => Kind::Handle(handle.bare()),
                    (None, Val::Address(..) | Val::Maybe(_) | Val::Params(_) | Val::Made(..)) => {
                        Kind::Number
                    }
                    (None, _) if facts::is_number(value) => Kind::Number,
                    (None, _) => Kind::Open,
                };
                let val = self.place(kind.clone(), val).kept().unless_record_literal();
                let written = self.written_int(value);
                self.forget(name);
                self.bind(name, kind, val);
                if let Some(slot) = self.names.change(name) {
                    slot.written = written;
                }
            }
            Node::LetTuple { names, value, .. } => {
                self.expr(value);
                for name in names {
                    self.forget(name);
                    self.bind(name, Kind::Open, Val::Other);
                }
            }
            Node::Assign { name, value, .. } => {
                let val = self.expr(value);
                let kind = self.names.get(name).map(|slot| slot.kind.clone());
                let val = self.place(kind.unwrap_or(Kind::Open), val);
                self.forget(name);
                if let Some(slot) = self.names.change(name) {
                    slot.val = val.kept().unless_record_literal();
                    slot.written = None;
                }
            }
            Node::Return { value, .. } => {
                let val = value
                    .as_deref()
                    .map_or(Val::Other, |value| self.expr(value));
                self.give(val);
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                return self.stmts(stmts);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.expr(cond);
                let other = else_branch.as_deref().unwrap_or_default();
                return self.branches(then_branch, other);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let on = self.expr(scrutinee);
                self.used(&on);
                return self.match_arms(arms);
            }
            Node::While { cond, body, .. } => {
                self.expr(cond);
                let sure = self.turns(cond);
                return self.loop_body("", body, sure);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.expr(start);
                self.expr(end);
                let bounds = (sums::literal(start), sums::literal(end));
                let sure = matches!(bounds, (Some(from), Some(to)) if from < to);
                return self.loop_body(var, body, sure);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.expr(collection);
                return self.loop_body(var, body, false);
            }
            Node::Print { args, .. } => self.print(args),
            Node::IndexAccess {
                receiver, index, ..
            } => return self.element(receiver, index),
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => self.store_element(receiver, index, value),
            // A closure is a function before the check runs.
            Node::FnDef(..) | Node::Closure(..) | Node::ImplBlock { .. } => {}
            Node::Ref { inner, .. } => {
                self.children(node);
                if let Some(slot) = name_of(inner).and_then(|name| self.names.change(name)) {
                    slot.val = Val::Other;
                }
            }
            _ => self.children(node),
        }
        Val::Other
    }
}
