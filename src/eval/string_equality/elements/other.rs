// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record or an enum with parts at the place of another one (see [`super`]), and the widths of
//! the fields of a record.

use std::slice::from_ref;

use crate::ast::{Node, TypeAnn};
use crate::eval::lower::fixed_array_struct::struct_field_width;

use super::super::borders::named;
use super::super::facts::{Decls, Env, Fact};
use super::super::slots::struct_key;
use super::bare;
use super::declared::Read;
use super::layout_class::product_and_tagged;

/// Is the float type `ty` the one of 64 bits? `None` for a type that is no float.
fn is_double(ty: &TypeAnn) -> Option<bool> {
    match ty {
        TypeAnn::ScalarF64 => Some(true),
        TypeAnn::ScalarF32 => Some(false),
        TypeAnn::Named(name) if name == "f64" => Some(true),
        TypeAnn::Named(name) if name == "f32" => Some(false),
        _ => None,
    }
}

impl Decls {
    /// Judge the value `value` of a place, with the fact `found`. The one fact of an `if` or a
    /// `match` whose arms give two types names no record: there each arm is judged, and gets a
    /// warning at most.
    pub(super) fn judge_value(
        &self,
        declared: &Fact,
        (value, found): (&Node, &Fact),
        env: &Env,
        most: Read,
    ) {
        self.judge_other(declared, found, value, most);
        self.place_payload(declared, value, env);
        let record = |fact: &Fact| matches!(fact, Fact::Record(_) | Fact::Boxed(_));
        if !record(declared) || record(found) {
            return;
        }
        let arm = |body: &[Node], env: &Env| {
            if let Some((last, found, env)) = self.tail_of(body, env) {
                self.judge_value(declared, (last, &found), &env, most.min(Read::Warned));
            }
        };
        match value {
            Node::Paren(inner, _) => arm(from_ref(&**inner), env),
            Node::Block { stmts, .. } => arm(stmts, env),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => {
                arm(then_branch, env);
                arm(other, env);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let matched = self.value_fact(scrutinee, env);
                for one in arms {
                    let mut env = env.clone();
                    self.bind_pattern(&one.pattern, matched.clone(), &mut env);
                    arm(from_ref(&one.body), &env);
                }
            }
            _ => {}
        }
    }

    /// Judge a record or an enum that is not read as the declared one, from the fact `found` of
    /// `value`. A report that the place has already stays. `most` is the strongest report that may
    /// be given.
    fn judge_other(&self, declared: &Fact, found: &Fact, value: &Node, most: Read) {
        let part = self.other_part(declared, found);
        // The interpreter reads the right field: the rule of the names gives its warning.
        if part.is_some() && self.reads_by_name() {
            return;
        }
        let ((declared, found), most) = match part {
            Some(part) => (part, most.min(Read::Warned)),
            None => ((declared, found), most),
        };
        let read = match (declared, found) {
            (Fact::Record(a), Fact::Record(b)) => self.reads_as(a, b),
            _ => self.reads_enum_as(declared, found),
        }
        .min(most);
        let (names, read) = match read {
            Read::Right => (self.two_layouts(declared, found), Read::Warned),
            _ => (named(declared).zip(named(found)), read),
        };
        let Some((want, found)) = names else {
            return;
        };
        let text = format!("{want} here, and this is {found}");
        self.report_other(read, false, text, value.span());
    }

    /// The first part of a tuple, an `Option` or a `Result` that holds a record of another layout
    /// than the one that is declared there.
    fn other_part<'a>(&self, declared: &'a Fact, found: &'a Fact) -> Option<(&'a Fact, &'a Fact)> {
        let of = |declared: &'a Fact, found: &'a Fact| match (declared, found) {
            (Fact::Record(a), Fact::Record(b)) => {
                (self.reads_as(a, b) != Read::Right).then_some((declared, found))
            }
            _ => self.other_part(declared, found),
        };
        match (declared, found) {
            (Fact::Tuple(a, _), Fact::Tuple(b, _)) if a.len() == b.len() => {
                a.iter().zip(b).find_map(|(a, b)| of(a, b))
            }
            (Fact::Sum(a, b, _), Fact::Sum(c, d, _)) => of(a, c).or_else(|| of(b, d)),
            _ => None,
        }
    }

    /// The names of a tuple or a record and of a tagged value at the place of one another. It only
    /// gets a warning: release 0.10.6 builds it.
    fn two_layouts(&self, declared: &Fact, found: &Fact) -> Option<(String, String)> {
        // An own type of the name `Option` or `Result` beside the built-in one, either way.
        let own = |fact: &Fact| match fact {
            Fact::Record(name) | Fact::Boxed(name) => {
                matches!(struct_key(name), "Option" | "Result")
            }
            _ => false,
        };
        if own(declared) || own(found) || !product_and_tagged(declared, found) {
            return None;
        }
        self.kind_name(declared).zip(self.kind_name(found))
    }

    /// A record and an enum with parts are addresses: a warning where another enum or a record
    /// stands at the place of an enum with parts, or an enum at the place of a record.
    fn reads_enum_as(&self, declared: &Fact, found: &Fact) -> Read {
        let apart = |a: &str, b: &str| bare(a) != bare(b);
        let record = |name: &str| self.layout(name).is_some();
        let other = match (declared, found) {
            (Fact::Boxed(a), Fact::Boxed(b)) => {
                a != b && self.is_enum(a) && self.is_enum(b) && self.reads_as(a, b) != Read::Right
            }
            (Fact::Boxed(a), Fact::Enum(b, _)) => self.is_enum(a) && apart(a, &b.name),
            (Fact::Boxed(a), Fact::Record(b)) => self.is_enum(a) && record(b) && apart(a, b),
            (Fact::Record(a), Fact::Boxed(b)) => record(a) && self.is_enum(b) && apart(a, b),
            (Fact::Record(a), Fact::Enum(b, _)) => record(a) && apart(a, &b.name),
            _ => false,
        };
        match other {
            true => Read::Warned,
            false => Read::Right,
        }
    }

    /// Does a record keep the parts of a field of the type `ty` in itself, as an array with a
    /// written length?
    pub(super) fn is_inline(&self, ty: &TypeAnn) -> bool {
        matches!(self.resolve(ty), TypeAnn::Array { .. })
    }

    /// The field of the record `y` that a build reads for the field `at` of the record `x`: the one
    /// that starts at its byte. `None` where no field starts there, or where `y` has a field of
    /// that name at another byte. Each field starts at the next multiple of its width, or of 8 for
    /// a wider one.
    pub(super) fn read_for(
        &self,
        x: &[(String, TypeAnn)],
        y: &[(String, TypeAnn)],
        at: usize,
    ) -> Option<usize> {
        let starts = |fields: &[(String, TypeAnn)]| -> Vec<i64> {
            let mut end = 0;
            let start = |(_, ty): &(String, TypeAnn)| {
                let width = struct_field_width(&self.resolve(ty)).0;
                let step = width.min(8);
                let start = (end + step - 1) / step * step;
                end = start + width;
                start
            };
            fields.iter().map(start).collect()
        };
        let byte = starts(x)[at];
        let there = starts(y).iter().position(|start| *start == byte)?;
        let named = y.iter().position(|(name, _)| *name == x[at].0);
        named.is_none_or(|named| named == there).then_some(there)
    }

    /// Has a record field of the type `u` the width of one of the type `t`? A record keeps a whole
    /// number in a slot of its width, so another width moves the fields behind it. A build reads a
    /// float by its place and rounds it, `mindc test` reads it by its name and does not.
    pub(super) fn same_width(&self, t: &TypeAnn, u: &TypeAnn) -> bool {
        // An alias has the width of its type, as the lowering reads it.
        let (t, u) = (self.resolve(t), self.resolve(u));
        if let (Some(t), Some(u)) = (is_double(&t), is_double(&u)) {
            return t == u;
        }
        !self.is_whole(&t)
            || !self.is_whole(&u)
            || struct_field_width(&t).0 == struct_field_width(&u).0
    }
}

/// Has the record `y` a field with the name of the field `at` of the record `x`, as another one
/// of its fields?
pub(super) fn named_elsewhere(x: &[(String, TypeAnn)], y: &[(String, TypeAnn)], at: usize) -> bool {
    let there = y.iter().position(|(name, _)| *name == x[at].0);
    there.is_some_and(|there| there != at)
}
