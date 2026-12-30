// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that belong to one function.
//!
//! A `const` inside a function is a name of its block, as a `let` is: it was no name at all, so
//! a read found the `const` of the file with that spelling, or none. A `const` that the block
//! reads is written as a `let` here, which each route knows. It keeps its value: an assignment
//! to it is refused.
//!
//! A function inside a function is seen in its block, and it sees no name of the function around:
//! a read of one is refused. So it is a function of the file under a name that no source can
//! write (`own_name`), and it is made one here. Each later pass then gives it what it gives every
//! function: names, types and a link name of its own, and none of the function around. A name
//! written with a module is none of the names here, a constant or a unit variant of the file stays
//! the one of the file, and a function that nothing names is not judged: one with a name that it
//! does not see stays as an empty function.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

mod block_names;
mod nodes;
mod own_name;

use std::collections::{BTreeMap, BTreeSet};

use super::Refusal;
use crate::ast::{FnDefData, Literal, Node, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_mut;
use block_names::Given;
pub(crate) use nodes::root;
use nodes::{file_values, has_function, unused_functions, uses};
pub(crate) use own_name::{as_written, is_inner};

/// What the names at one place of a function are.
#[derive(Default, Clone)]
struct Scope {
    /// The constants of the function that are seen here, with a value that a store can change.
    consts: BTreeMap<String, Given>,
    /// The constants of a function around, which are not seen here.
    outer: BTreeSet<String>,
    /// The names of the functions inside functions that are seen here.
    renamed: BTreeMap<String, String>,
    /// The type parameters of the functions that are open here.
    type_params: Vec<String>,
    in_function: bool,
    inner_fn: bool, // of a function inside a function, outside of its closures
    /// Is a function inside this one? Only then are the `locals` collected.
    nests: bool,
    locals: BTreeSet<String>, // the names that are bound here
    /// The names of a function around, which a function inside does not see.
    hidden: BTreeSet<String>,
}

impl Scope {
    /// Another binding takes `name`.
    fn bind(&mut self, name: &str) {
        self.consts.remove(name);
        self.outer.remove(name);
        self.renamed.remove(name);
        self.hidden.remove(name);
        if self.nests {
            self.locals.insert(name.to_string());
        }
    }
}

/// The place of a list of statements, and the written name and the parameter types of a function
/// that it declares.
type Inner = (Span, String, Vec<TypeAnn>);

/// The place of a method call -> the constant of a function that it, or a part of it, is called on.
type OnConst = BTreeMap<(usize, usize), String>;

struct Walk<'o> {
    count: usize, // of the functions inside functions up to here
    // The functions inside of the item that is walked, for the list of that item.
    lifted: Vec<Node>,
    seen: Vec<Inner>,
    /// The method calls on a constant of a function, by their places.
    on_const: OnConst,
    of_file: BTreeSet<String>, // the constants and the unit variants
    file_types: BTreeSet<String>,
    /// The places of the names that are written with a module.
    qualified: BTreeSet<(usize, usize)>,
    /// The places of the functions inside functions that nothing names. At the end of its block
    /// one of them is still here when it has a name that it does not see.
    unused: BTreeSet<(usize, usize)>,
    /// The places of the types of a function that a line above or a function inside reads.
    outer_types: BTreeSet<(usize, usize, String)>,
    out: &'o mut Vec<Refusal>,
}

impl Walk<'_> {
    fn refuse(&mut self, at: Span, message: String) {
        self.out.push((at, "E2001", message));
    }

    fn keeps(&mut self, name: &str, at: Span) {
        let message = format!(
            "`{name}` is a `const` of this function and keeps its value: declare it with \
             `let mut` to change it"
        );
        self.refuse(at, message);
    }

    fn unseen(&mut self, name: &str, at: Span) {
        let message = format!(
            "`{name}` is a `const` of the function around, and this closure or function does \
             not see it: name it in the capture list, `|{name}; ..|`, or declare it here"
        );
        self.refuse(at, message);
    }

    fn around(&mut self, name: &str, at: Span) {
        let message = format!(
            "`{name}` is a name of the function around, and a function inside a function does \
             not see it: give it as a parameter"
        );
        self.refuse(at, message);
    }

    /// Does a function inside a function read the file by `name`, whatever the function around
    /// has? It captures nothing, so it reads the constant or the unit variant of the file.
    fn of_file(&self, scope: &Scope, name: &str) -> bool {
        scope.inner_fn && self.of_file.contains(name)
    }

    /// The statements of one block, each with the names of the ones before it.
    fn list(&mut self, statements: &mut Vec<Node>, around: &Scope) {
        let mut scope = around.clone();
        let from = self.lifted.len();
        if scope.in_function {
            unused_functions(statements, &mut self.unused);
            self.own_functions(statements, &mut scope);
        }
        for at in 0..statements.len() {
            let (head, rest) = statements.split_at_mut(at + 1);
            let statement = &mut head[at];
            self.node(statement, &scope);
            let found = match statement {
                Node::Let { name, .. } => {
                    scope.bind(name);
                    None
                }
                Node::LetTuple { names, .. } => {
                    names.iter().for_each(|n| scope.bind(n));
                    None
                }
                Node::Const {
                    name,
                    ty,
                    value,
                    span,
                    ..
                } => {
                    scope.bind(name);
                    let read = rest.iter().any(|n| uses(n, name));
                    read.then(|| (name.clone(), ty.clone(), value.clone(), *span))
                }
                _ => None,
            };
            if let Some((name, ann, value, span)) = found {
                scope
                    .consts
                    .insert(name.clone(), block_names::given(&ann, &value));
                *statement = Node::Let {
                    name,
                    mutable: false,
                    ann,
                    value,
                    span,
                };
            }
        }
        if scope.in_function {
            self.lift(statements, &scope.type_params);
            self.own_aliases(statements, from);
        }
    }

    fn function(&mut self, function: &mut FnDefData, at: Span, around: &Scope) {
        let mut inner = Scope {
            renamed: around.renamed.clone(),
            type_params: around.type_params.clone(),
            in_function: true,
            inner_fn: around.in_function,
            nests: around.nests || function.body.iter().any(has_function),
            ..Scope::default()
        };
        inner
            .type_params
            .extend(function.type_params.iter().cloned());
        inner.outer.extend(around.outer.iter().cloned());
        inner.outer.extend(around.consts.keys().cloned());
        inner.hidden.extend(around.hidden.iter().cloned());
        inner.hidden.extend(around.locals.iter().cloned());
        function.params.iter().for_each(|p| inner.bind(&p.name));
        let (told, lifted) = (self.out.len(), self.lifted.len());
        self.list(&mut function.body, &inner);
        // Nothing runs it, so no name in it is read.
        if self.out.len() == told {
            self.unused.remove(&(at.start(), at.end()));
        } else if self.unused.contains(&(at.start(), at.end())) {
            self.out.truncate(told);
            self.lifted.truncate(lifted);
        }
    }

    /// The names of `scope` without those that `pattern` binds.
    fn bound(pattern: &Pattern, scope: &mut Scope) {
        match pattern {
            Pattern::Ident(name) => scope.bind(name),
            Pattern::Tuple(parts) => parts.iter().for_each(|p| Self::bound(p, scope)),
            Pattern::EnumVariant { args, .. } => args.iter().for_each(|p| Self::bound(p, scope)),
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, p)| Self::bound(p, scope));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// The items of the file. A `const` of the file, and of a `module` block, stays as it is.
    fn items(&mut self, items: &mut Vec<Node>) {
        let file = Scope::default();
        // A block in the value of a constant is one of a function.
        let value = Scope {
            in_function: true,
            ..Scope::default()
        };
        for mut item in std::mem::take(items) {
            match &mut item {
                Node::Block { stmts, .. } => self.items(stmts),
                Node::FnDef(..) | Node::ImplBlock { .. } => self.node(&mut item, &file),
                _ => self.node(&mut item, &value),
            }
            items.push(item);
            items.append(&mut self.lifted);
        }
    }

    fn node(&mut self, node: &mut Node, scope: &Scope) {
        match node {
            // A name written with a module is the one of the module.
            Node::Lit(Literal::Ident(_), span) | Node::Call { span, .. }
                if self.qualified.contains(&(span.start(), span.end())) => {}
            Node::Lit(Literal::Ident(name), span)
                if scope.outer.contains(name.as_str()) && !self.of_file(scope, name) =>
            {
                self.unseen(name, *span);
            }
            Node::Call { callee, span, .. } if scope.outer.contains(callee.as_str()) => {
                self.unseen(callee, *span);
            }
            Node::Lit(Literal::Ident(name), span)
                if scope.hidden.contains(name.as_str()) && !self.of_file(scope, name) =>
            {
                self.around(name, *span);
            }
            Node::Call { callee: name, .. } | Node::Lit(Literal::Ident(name), _) => {
                if let Some(own) = scope.renamed.get(name.as_str()) {
                    name.clone_from(own);
                }
            }
            Node::Assign { name, span, .. } => {
                if scope.consts.contains_key(name.as_str()) || scope.outer.contains(name.as_str()) {
                    self.keeps(name, *span);
                } else if scope.hidden.contains(name.as_str()) {
                    self.around(name, *span);
                }
            }
            Node::IndexAssign { receiver, span, .. } | Node::FieldAssign { receiver, span, .. } => {
                if let Some(name) = root(receiver).filter(|name| scope.consts.contains_key(*name)) {
                    let name = name.to_string();
                    self.keeps(&name, *span);
                }
            }
            _ => {}
        }
        if !scope.consts.is_empty() {
            self.give(node, scope);
        }
        match node {
            Node::FnDef(function, at) => self.function(function, *at, scope),
            Node::ImplBlock { methods, .. } => {
                methods.iter_mut().for_each(|m| self.node(m, scope));
            }
            Node::Closure(closure, _) => {
                let mut inner = Scope {
                    renamed: scope.renamed.clone(),
                    type_params: scope.type_params.clone(),
                    in_function: true,
                    ..Scope::default()
                };
                inner.outer.clone_from(&scope.outer);
                inner.hidden.clone_from(&scope.hidden);
                for (name, value) in &scope.consts {
                    if closure.captures.contains(name) {
                        inner.consts.insert(name.clone(), value.clone());
                    } else {
                        inner.outer.insert(name.clone());
                    }
                }
                closure.params.iter().for_each(|p| inner.bind(&p.name));
                self.list(&mut closure.body, &inner);
            }
            Node::Block { stmts, .. } => self.list(stmts, scope),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, scope);
                self.list(then_branch, scope);
                if let Some(else_branch) = else_branch {
                    self.list(else_branch, scope);
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, scope);
                self.node(end, scope);
                let mut inner = scope.clone();
                inner.bind(var);
                self.list(body, &inner);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, scope);
                let mut inner = scope.clone();
                inner.bind(var);
                self.list(body, &inner);
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond, scope);
                self.list(body, scope);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body, scope),
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, scope);
                for arm in arms {
                    let mut inner = scope.clone();
                    Self::bound(&arm.pattern, &mut inner);
                    if let Some(guard) = &mut arm.guard {
                        self.node(guard, &inner);
                    }
                    self.node(&mut arm.body, &inner);
                }
            }
            _ => node_children_mut(node)
                .into_iter()
                .for_each(|n| self.node(n, scope)),
        }
    }
}

/// Write each read `const` of a function as a `let`, give the inner functions names of their
/// own, and collect what is refused. `qualified` are the names written with a module. The inner
/// functions come back with the places where they are seen, then the method calls on a constant
/// and the types of a function that a line above or a function inside reads.
pub(super) fn apply(
    items: &mut Vec<Node>,
    qualified: &[(Span, String)],
    out: &mut Vec<Refusal>,
) -> (Vec<Inner>, OnConst, BTreeSet<(usize, usize, String)>) {
    let (mut values, mut types) = (Vec::new(), Vec::new());
    file_values(items, &mut values);
    block_names::file_types(items, &mut types);
    let of_file = values.into_iter().collect();
    let qualified = qualified.iter().map(|(at, _)| (at.start(), at.end()));
    let mut walk = Walk {
        count: 0,
        lifted: Vec::new(),
        seen: Vec::new(),
        on_const: OnConst::new(),
        of_file,
        file_types: types.into_iter().collect(),
        qualified: qualified.collect(),
        unused: BTreeSet::new(),
        outer_types: BTreeSet::new(),
        out,
    };
    walk.items(items);
    (walk.seen, walk.on_const, walk.outer_types)
}
