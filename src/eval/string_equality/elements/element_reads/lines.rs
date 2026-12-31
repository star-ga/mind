// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the lines of a module do with records. Each module of a project asks for the lines of all
//! of them, so they are read once for a project.

#[cfg(feature = "cross-module-imports")]
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;
#[cfg(feature = "cross-module-imports")]
use std::sync::{Arc, Weak};

use crate::ast::{FnDefData, Module, Node, Pattern};
#[cfg(feature = "cross-module-imports")]
use crate::eval::string_equality::ProjectModules;
use crate::eval::struct_resolver::{FieldAccessTypes, build_field_access_types};
use crate::type_checker::nerve_walk;

use super::super::bare;
use super::names::Names;

/// A project and the lines of its modules.
#[cfg(feature = "cross-module-imports")]
type ProjectLines = (Weak<ProjectModules>, Rc<Vec<Lines>>);

#[cfg(feature = "cross-module-imports")]
thread_local! {
    /// The one that this thread checks.
    static READ: RefCell<Option<ProjectLines>> = const { RefCell::new(None) };
}

/// The lines of each module of the project.
#[cfg(feature = "cross-module-imports")]
pub(super) fn of_project() -> Rc<Vec<Lines>> {
    let Some(project) = crate::ir::with_global_enums(|g| g.string_project.clone()) else {
        return Rc::default();
    };
    let this = Arc::downgrade(&project);
    let known = READ.with_borrow(|read| {
        let read = read.as_ref().filter(|(of, _)| of.ptr_eq(&this));
        read.map(|(_, lines)| Rc::clone(lines))
    });
    known.unwrap_or_else(|| {
        let modules = project.modules.iter();
        let lines: Rc<Vec<Lines>> = Rc::new(modules.map(|(_, m)| Lines::of(&m.items)).collect());
        READ.set(Some((this, Rc::clone(&lines))));
        lines
    })
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn of_project() -> Rc<Vec<Lines>> {
    Rc::default()
}

/// What the lines of a module say about records.
#[derive(Default)]
pub(super) struct Lines {
    /// The fields that they read, store or take by a pattern, each with its record where the type
    /// is known. A record that a literal beside the line makes has no part in it.
    fields: BTreeSet<(Option<String>, String)>,
    /// The records that they declare, the other names of types and the records of the literals.
    pub(super) declared: BTreeSet<String>,
    pub(super) aliases: BTreeSet<String>,
    pub(super) literals: BTreeSet<String>,
}

impl Lines {
    pub(super) fn of(items: &[Node]) -> Self {
        let module = Module {
            items: items.to_vec(),
            spelling: Default::default(),
        };
        let records = build_field_access_types(&module);
        let mut lines = Self::default();
        let mut constants = BTreeSet::new();
        let mut functions: Vec<&FnDefData> = Vec::new();
        for item in items {
            if let Node::Const { name, .. } | Node::Let { name, .. } = item {
                constants.insert(name.as_str());
            }
            nerve_walk::walk(item, &mut |node| match node {
                Node::FnDef(fd, _) => functions.push(fd),
                Node::StructDef { name, .. } => drop(lines.declared.insert(name.clone())),
                Node::TypeAlias { name, .. } => drop(lines.aliases.insert(name.clone())),
                Node::StructLit { name, .. } => drop(lines.literals.insert(name.clone())),
                _ => {}
            });
        }
        for fd in functions {
            let names = Names::of(fd, &constants);
            for stmt in &fd.body {
                nerve_walk::walk(stmt, &mut |node| lines.note(node, &names, &records));
            }
        }
        lines
    }

    fn note(&mut self, node: &Node, names: &Names, records: &FieldAccessTypes) {
        match node {
            Node::FieldAccess {
                receiver,
                field,
                span,
            }
            | Node::FieldAssign {
                receiver,
                field,
                span,
                ..
            } if !names.is_own(receiver) => {
                let record = records.get(span).cloned();
                self.fields.insert((record, field.clone()));
            }
            Node::Match { arms, .. } => arms.iter().for_each(|arm| self.take(&arm.pattern)),
            _ => {}
        }
    }

    /// The fields that `pattern` takes out of a record.
    fn take(&mut self, pattern: &Pattern) {
        match pattern {
            Pattern::EnumStruct { path, fields } => {
                for (field, part) in fields {
                    self.fields.insert((Some(path.clone()), field.clone()));
                    self.take(part);
                }
            }
            Pattern::EnumVariant { args: parts, .. } | Pattern::Tuple(parts) => {
                parts.iter().for_each(|part| self.take(part));
            }
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// The fields of a record that can be `a` or `b`.
    pub(super) fn fields_of<'l>(
        &'l self,
        a: &'l str,
        b: &'l str,
    ) -> impl Iterator<Item = &'l String> {
        let can_be = move |of: &String| {
            [bare(a), bare(b)].contains(&bare(of)) || self.aliases.contains(bare(of))
        };
        let of_these = self.fields.iter();
        of_these
            .filter(move |(record, _)| record.as_ref().is_none_or(can_be))
            .map(|(_, field)| field)
    }
}
