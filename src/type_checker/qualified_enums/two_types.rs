// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusal of a bare type name that means two types in a module.

use std::cell::{OnceCell, RefCell};
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Pattern, Span};
use crate::parser::trivia::blank_comments_and_texts;
use crate::project::active_module_table::qualified::written_path;
use crate::qualified_enums::current_module_path;
use crate::qualified_enums::exported::two_types::TwoTypes;
use crate::type_checker::nerve_walk::for_each_child;

/// What one module is asked for each type that it writes, worked out at the first question.
pub(super) struct Question<'a> {
    module: &'a Module,
    imports: &'a [String],
    coming: OnceCell<BTreeSet<String>>,
    /// `None` for a name with one type.
    answers: RefCell<BTreeMap<String, Option<String>>>,
    /// The functions with type parameters.
    generic: OnceCell<Vec<(Span, &'a [String])>>,
}

impl<'a> Question<'a> {
    pub(super) fn of(module: &'a Module, imports: &'a [String]) -> Self {
        Self {
            module,
            imports,
            coming: OnceCell::new(),
            answers: RefCell::default(),
            generic: OnceCell::new(),
        }
    }

    /// The refusal of the type `name` at `span`, where a line `use a.Name;` gives it and another
    /// type of that name can come to the module.
    pub(super) fn refusal(&self, name: &str, span: Span) -> Option<String> {
        self.answer(name)
            .filter(|_| !self.is_type_param(name, span))
    }

    fn answer(&self, name: &str) -> Option<String> {
        // Only a line `use a.Name;` gives a name two types: no other one is written down.
        if !self.gives(name) {
            return None;
        }
        let known = self.answers.borrow().get(name).cloned();
        known.unwrap_or_else(|| {
            let answer = self.two_types(name).map(|two| text(name, &two));
            let mut answers = self.answers.borrow_mut();
            answers.insert(name.to_string(), answer.clone());
            answer
        })
    }

    /// The refusals of the enums that variants name by a bare name: `S::P(1)` and `S::P(k) =>`
    /// need no type beside them to read a value of the other `S`.
    pub(super) fn of_variants(&self, src: &str) -> Vec<(Span, String)> {
        let mut found = Vec::new();
        // Only an import gives a name: a file without one asks nothing.
        if self.imports.is_empty() {
            return found;
        }
        // `pattern`: where the pattern of the arm at `span` ends.
        let mut ask = |path: &str, span: Span, pattern: Option<usize>| {
            let enum_path = path.rsplit_once("::").or_else(|| path.rsplit_once('.'));
            let name = enum_path.and_then(|(path, _)| path.rsplit([':', '.']).next());
            // The parser writes the owner of an enum into the path: the text says what stands there.
            let name = name.filter(|name| {
                self.gives(name)
                    && match pattern {
                        Some(end) => pattern_has_bare(src, (span.start(), end), name),
                        None => src
                            .get(span.start()..)
                            .is_some_and(|text| starts_bare(text, name)),
                    }
            });
            let refusal = name.and_then(|name| self.answer(name));
            found.extend(refusal.map(|refusal| (span, refusal)));
        };
        self.each_node(&mut |node| match node {
            Node::Call {
                callee: path, span, ..
            }
            | Node::StructLit {
                name: path, span, ..
            }
            | Node::Lit(Literal::Ident(path), span) => ask(path, *span, None),
            Node::Match { arms, .. } => {
                for arm in arms {
                    let guard = arm.guard.as_ref().map(|guard| guard.span().start());
                    let end = Some(guard.unwrap_or(arm.span.end()));
                    let mut pending = vec![&arm.pattern];
                    while let Some(pattern) = pending.pop() {
                        match pattern {
                            Pattern::EnumVariant { path, args } => {
                                ask(path, arm.span, end);
                                pending.extend(args);
                            }
                            Pattern::EnumStruct { path, fields } => {
                                ask(path, arm.span, end);
                                pending.extend(fields.iter().map(|(_, pattern)| pattern));
                            }
                            Pattern::Tuple(items) => pending.extend(items),
                            _ => {}
                        }
                    }
                }
            }
            _ => {}
        });
        found
    }

    /// Does an import name an item `name`?
    fn gives(&self, name: &str) -> bool {
        let mut items = self.imports.iter().map(|import| import.rsplit('.').next());
        items.any(|item| item == Some(name))
    }

    fn two_types(&self, name: &str) -> Option<TwoTypes> {
        crate::ir::with_global_enums(|g| {
            let registry = &g.qualified;
            let current = current_module_path();
            let records = &g.qualified_structs;
            let make = || registry.coming(self.imports, records, &self.written());
            let scope = (self.imports, current.as_deref());
            let coming = || self.coming.get_or_init(make);
            registry.two_types(name, scope, coming, records)
        })
    }

    /// The paths of the functions, the constants and the types of other files that the module
    /// names, `qa.f`, and the bare names of the functions that it calls and does not have.
    fn written(&self) -> BTreeSet<String> {
        let mut own: BTreeSet<&str> = BTreeSet::new();
        self.each_node(&mut |node| {
            if let Node::FnDef(function, _) = node {
                own.insert(&function.name);
            }
        });
        let mut written: BTreeSet<String> = self.imports.iter().cloned().collect();
        self.each_node(&mut |node| {
            let Some(path) = path_of(node) else {
                return;
            };
            // `qa.S::P` names the type `qa.S`.
            let path = path.rsplit_once("::").map_or(path.as_str(), |(of, _)| of);
            let is_call = matches!(node, Node::Call { .. }) && !own.contains(path);
            if is_call || path.contains(['.', ':']) {
                written.insert(path.replace("::", "."));
            }
        });
        written
    }

    /// Does `span` stand in a function that has a type parameter `name`?
    fn is_type_param(&self, name: &str, span: Span) -> bool {
        let generic = self.generic.get_or_init(|| {
            let mut found = Vec::new();
            self.each_node(&mut |node| match node {
                Node::FnDef(function, of) if !function.type_params.is_empty() => {
                    found.push((*of, function.type_params.as_slice()));
                }
                _ => {}
            });
            found
        });
        let is_inside = |of: &Span| of.start() <= span.start() && span.end() <= of.end();
        let mut functions = generic.iter().filter(|(of, _)| is_inside(of));
        functions.any(|(_, params)| params.iter().any(|param| param == name))
    }

    fn each_node(&self, seen: &mut impl FnMut(&'a Node)) {
        let mut pending: Vec<&Node> = self.module.items.iter().collect();
        while let Some(node) = pending.pop() {
            seen(node);
            for_each_child(node, &mut |child| pending.push(child));
        }
    }
}

/// The path that `node` names: `qa.C`. The parser keeps the module of a constant and of a call
/// beside the tree.
fn path_of(node: &Node) -> Option<String> {
    let (of, name) = match node {
        Node::Lit(Literal::Ident(name), span)
        | Node::Call {
            callee: name, span, ..
        } => {
            // A name with its path has no word beside the tree.
            let of = (!name.contains('.')).then(|| written_path(*span));
            (of.flatten(), name)
        }
        Node::StructLit { name, .. } => (None, name),
        Node::FieldAccess {
            receiver, field, ..
        } => (Some(path_of(receiver)?), field),
        Node::MethodCall {
            receiver, method, ..
        } => (Some(path_of(receiver)?), method),
        _ => return None,
    };
    Some(of.map_or_else(|| name.clone(), |of| format!("{of}.{name}")))
}

/// Does `text` start with `name` before a variant, with no module before it?
fn starts_bare(text: &str, name: &str) -> bool {
    let after = text.strip_prefix(name).map(str::trim_start);
    after.is_some_and(|after| after.starts_with("::") || after.starts_with('.'))
}

/// Does `name` stand so in the pattern of the arm at `start`, which ends before the arrow, or at
/// `end`, where its guard is? Its comments and texts are no code.
fn pattern_has_bare(src: &str, (start, end): (usize, usize), name: &str) -> bool {
    let code = blank_comments_and_texts(src.get(start..end).unwrap_or_default());
    let code = code.split("=>").next().unwrap_or_default();
    let is_path = |c: char| c.is_alphanumeric() || matches!(c, '_' | '.' | ':');
    code.match_indices(name).any(|(at, _)| {
        let is_bare = !code[..at].chars().next_back().is_some_and(is_path);
        is_bare && starts_bare(&code[at..], name)
    })
}

fn text(name: &str, two: &TwoTypes) -> String {
    let (own, other, kind) = (&two.own, &two.other, two.kind);
    let file = |record: &str| {
        record
            .rsplit_once('.')
            .map_or("", |(file, _)| file)
            .to_string()
    };
    let (here, there) = (file(own), file(other));
    let head =
        format!("ambiguous bare type `{name}`: it means two {kind}s here, `{own}` and `{other}`");
    if !two.is_given {
        return format!(
            "{head}, which the `export` list of `{there}` leaves out: write `{own}` with \
             `import {here};` where `{here}` makes the value; a value of `{there}` needs no \
             written type, or `{name}` in that list and `{other}`"
        );
    }
    if two.is_the_one_of_0108 {
        return format!(
            "{head}; release 0.10.8 took it for `{other}`: write `{other}` with `import {there};` \
             to keep that, or `{own}` with `import {here};` where `{here}` makes the value"
        );
    }
    format!(
        "{head}: write the {kind} of the value, `{own}` with `import {here};` or `{other}` with \
         `import {there};`"
    )
}
