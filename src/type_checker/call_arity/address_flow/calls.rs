// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions of the module (what each one does with its parameters, what a call does), the
//! fields of a record and the names of a pattern.

use super::Flow;
use super::facts::{self, Kind, Slot, Summary};
use super::values::{Handle, Val};
use super::ways::may_leave;
use crate::ast::{FnDefData, Node, Pattern, Span};

impl<'a> Flow<'a> {
    pub(super) fn bind(&mut self, name: &'a str, kind: Kind<'a>, val: Val<'a>) {
        self.slots.push(Slot {
            name,
            kind,
            val,
            written: None,
        });
    }

    pub(super) fn slot(&mut self, name: &str) -> Option<&mut Slot<'a>> {
        self.slots.iter_mut().rev().find(|slot| slot.name == name)
    }

    pub(super) fn function(&mut self, fd: &'a FnDefData) -> Summary<'a> {
        self.slots.clear();
        self.now = Summary::default();
        self.in_main = fd.name == "main";
        let kind = |ty| self.facts.kind(ty, &fd.type_params);
        self.ret = fd.ret_type.as_ref().map_or(Kind::Open, kind);
        for (at, param) in fd.params.iter().enumerate() {
            let kind = self.facts.kind(&param.ty, &fd.type_params);
            let val = match kind.clone() {
                Kind::Number => Val::Params(facts::bit(at)),
                Kind::Handle(handle) => Val::Handle(Handle {
                    bit: facts::bit(at),
                    ..handle
                }),
                Kind::Open => Val::Other,
            };
            self.bind(&param.name, kind, val);
        }
        let tail = self.stmts(&fd.body);
        if !fd.body.last().is_some_and(returns) {
            // Behind a way out, the last value is not the result of each run.
            if fd.body.iter().any(may_leave) {
                self.on_one_way(|flow| flow.give(tail));
            } else {
                self.give(tail);
            }
        }
        self.texted.clear();
        std::mem::take(&mut self.now)
    }

    /// `val` is a result of the function.
    pub(super) fn give(&mut self, val: Val<'a>) {
        let val = self.place(self.ret.clone(), val);
        if self.in_main {
            self.handed_out(&val);
        }
        self.now.ret = Some(match self.now.ret.take() {
            Some(old) => old.merge(val),
            None => val,
        });
    }

    pub(super) fn call(&mut self, callee: &str, span: Span, args: Vec<Val<'a>>) -> Val<'a> {
        if let Some(fd) = self.facts.own(callee, span) {
            return self.call_own(fd, args.into_iter());
        }
        self.written(callee, &args);
        args.iter().for_each(|arg| self.used(arg));
        match self.facts.result(callee, span) {
            Kind::Handle(handle) => Val::Handle(handle),
            _ => Val::Other,
        }
    }

    pub(super) fn call_own(
        &mut self,
        fd: &'a FnDefData,
        args: impl Iterator<Item = Val<'a>>,
    ) -> Val<'a> {
        // A call inside of a recursion: every argument goes to a place that is not known.
        let unknown = Summary {
            used: u64::MAX,
            ..Summary::default()
        };
        let callee = self.done.get(fd.name.as_str()).cloned().unwrap_or(unknown);
        let mut given = Val::Other;
        for (at, (arg, param)) in args.zip(&fd.params).enumerate() {
            // The callee of a closure call is its name, which has a report of its own (E2037).
            let kind = match param.name.starts_with("__clenv_self_") {
                true => Kind::Open,
                false => self.facts.kind(&param.ty, &fd.type_params),
            };
            let open = matches!(kind, Kind::Open);
            let arg = self.place(kind, arg);
            let bit = facts::bit(at);
            if open || callee.used & bit != 0 {
                self.used(&arg);
            } else {
                let out = arg.clone().kept();
                if callee.shown & bit != 0 {
                    self.shown(&out);
                }
                if callee.made & bit != 0 {
                    self.handed_out(&out);
                }
                if callee.some & bit != 0 {
                    self.on_one_way(|flow| flow.handed_out(&out));
                }
            }
            if callee.read & bit != 0 {
                self.read(&arg);
            }
            let from = match callee.ret {
                Some(Val::Params(bits)) => bits,
                Some(Val::Made(bits, _)) => bits & !callee.used,
                _ => 0,
            };
            if from & bit != 0 {
                given = given.plus(arg);
            }
        }
        match callee.ret {
            Some(Val::Params(_)) => given,
            Some(Val::Made(_, sure)) => given.through(sure),
            Some(Val::Handle(handle)) => Val::Handle(handle.bare()),
            Some(val @ (Val::Address(..) | Val::Maybe(_) | Val::Wrong(..) | Val::Summed(_))) => val,
            _ => Val::Other,
        }
    }

    /// Only a record that a literal made and that one name has knows its fields.
    pub(super) fn set_field(&mut self, record: &mut Handle<'a>, field: &'a str, val: Val<'a>) {
        let val = self.place(self.facts.field(record, field), val);
        self.used(&val);
        if let Some(known) = &mut record.fields {
            known.retain(|(name, _)| *name != field);
            known.push((field, val.kept().without_fields()));
        }
    }

    pub(super) fn bind_pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.bind(name, Kind::Open, Val::Other),
            Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
                args.iter().for_each(|part| self.bind_pattern(part));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, part)| self.bind_pattern(part));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}

/// Does the statement leave the function on each way, so that no value stands behind it?
fn returns(node: &Node) -> bool {
    match node {
        Node::Return { .. } => true,
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => then_branch.last().is_some_and(returns) && other.last().is_some_and(returns),
        _ => false,
    }
}
