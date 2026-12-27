// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another layout that a function of this module gets as an argument or gives back.
//! The walk gives it a warning. It is refused where a line that surely runs reads another word of
//! it: a line of the body that gets the argument, or a line that calls the function that gives it.

use crate::ast::{FnDefData, Node, TypeAnn};
use crate::type_checker::nerve_walk;

use super::super::RefusedKind;
use super::super::facts::{Decls, Env, Fact, fn_key};
use super::bare;
use super::certain::{Step, first, is_name, literal_of};

/// One such record, at the place of its warning.
pub(in super::super) struct Handed {
    at: (usize, usize),
    function: String,
    /// The number of the parameter; `None` for the result.
    parameter: Option<usize>,
    declared: Fact,
    value: Node,
    env: Env,
}

/// The one function of `functions` with the name `name`.
fn the_one<'a>(functions: &[&'a FnDefData], name: &str) -> Option<&'a FnDefData> {
    let mut named = functions.iter().filter(|fd| fn_key(&fd.name) == name);
    let one = named.next()?;
    named.next().is_none().then_some(*one)
}

/// Does the body of `fd` give back a value at one place only?
fn gives_once(fd: &FnDefData) -> bool {
    let mut places = usize::from(!matches!(fd.body.last(), Some(Node::Return { .. })));
    for stmt in &fd.body {
        nerve_walk::walk(stmt, &mut |node| {
            places += usize::from(matches!(node, Node::Return { .. }));
        });
    }
    places == 1
}

impl Decls {
    /// Note `value`, given to the parameter `parameter` of `function` or given back by it, where
    /// the walk has just warned of its layout.
    pub(in super::super) fn note_handed(
        &self,
        (function, parameter): (&str, Option<usize>),
        declared: &Fact,
        value: &Node,
        env: &Env,
    ) {
        let at = (value.span().start(), value.span().end());
        let kind = self.misplaced.borrow().get(&at).map(|found| found.kind);
        let warned = [RefusedKind::ReadAs(false), RefusedKind::TypeLater];
        if matches!(declared, Fact::Record(_)) && kind.is_some_and(|kind| warned.contains(&kind)) {
            self.handed.borrow_mut().push(Handed {
                at,
                function: fn_key(function).to_string(),
                parameter,
                declared: declared.clone(),
                value: value.clone(),
                env: env.clone(),
            });
        }
    }

    /// Refuse each noted record of `runs`, the statements of the module, that is surely misread.
    pub(in super::super) fn settle_handed(&self, runs: &[&[Node]]) {
        let handed = self.handed.take();
        if handed.is_empty() {
            return;
        }
        let mut functions: Vec<&FnDefData> = Vec::new();
        for item in runs.iter().flat_map(|run| run.iter()) {
            nerve_walk::walk(item, &mut |node| {
                if let Node::FnDef(fd, _) = node {
                    functions.push(fd);
                }
            });
        }
        for record in handed.iter().filter(|r| self.is_misread(r, &functions)) {
            if let Some(found) = self.misplaced.borrow_mut().get_mut(&record.at) {
                found.kind = RefusedKind::Place(false);
            }
        }
    }

    fn is_misread(&self, record: &Handed, functions: &[&FnDefData]) -> bool {
        let mut bodies = functions.iter().map(|fd| fd.body.as_slice());
        let literal = bodies.find_map(|body| literal_of(&record.value, body, &record.env));
        let Some((literal, function)) = literal.zip(the_one(functions, &record.function)) else {
            return false;
        };
        let found = self.value_for(&record.declared, literal, &record.env);
        let (Fact::Record(a), Fact::Record(b)) = (&record.declared, &found) else {
            return false;
        };
        // `q.get()` reads the field `get` of `q`: no function `q_get` is called.
        if record.parameter == Some(0) && self.names_field(b, &record.function) {
            return false;
        }
        let another = |fields: &[&str]| self.misreads((a, b), fields, literal, &record.env);
        let named = |lines: &[Node], name: &str| {
            let wrong = |root: &Node, fields: &[&str]| is_name(root, name) && another(fields);
            first(lines, name, &wrong) == Step::Found
        };
        if let Some(index) = record.parameter {
            let parameter = function.params.get(index);
            return parameter.is_some_and(|p| named(&function.body, &p.name));
        }
        let calls = |node: &Node| matches!(node, Node::Call { callee, .. } if fn_key(callee) == record.function);
        let of_type = |ann: &Option<TypeAnn>| {
            let written = ann.as_ref().map(|ty| self.fact_in(ty, &record.env));
            written.is_none_or(|written| written == record.declared)
        };
        // The record is read at the call itself, or by the name that the call is bound to: a name
        // of another written type reads it by that type.
        let wrong = |root: &Node, fields: &[&str]| calls(root) && another(fields);
        gives_once(function)
            && functions.iter().any(|fd| {
                fd.body.iter().enumerate().any(|(at, stmt)| {
                    first([stmt], "", &wrong) == Step::Found
                        || matches!(stmt, Node::Let { name, ann, value, .. }
                            if calls(value) && of_type(ann) && named(&fd.body[at + 1..], name))
                })
            })
    }

    /// Is `function` the name `{record}_{field}` for a field of the record `record`?
    fn names_field(&self, record: &str, function: &str) -> bool {
        let owner = format!("{}_", bare(record).to_lowercase());
        let field = function.strip_prefix(&owner);
        field.is_some_and(|field| self.field_ty(record, field).is_some())
    }
}
