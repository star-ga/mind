// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `type` and a `const` of a block of a function.
//!
//! The name of a `type` holds from its place to the end of its block and hides one of the file.
//! Each later pass knows the types of the file only, so the target is written in the place of the
//! name here. A `const` keeps its value: each use gives a new one, so a list, a map, a set or a
//! text that the block gives on is written again there, and no change reaches the name.

use std::rc::Rc;

use super::{Scope, Walk, root};
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::type_aliases::each_name;
use crate::eval::type_names::{each_type, own_types};
use crate::parser::unit_variants::walk;
use crate::type_checker::nerve_walk;

/// The types of a file.
pub(super) fn file_types(items: &[Node], names: &mut Vec<String>) {
    for item in items {
        match item {
            Node::Block { stmts, .. } => file_types(stmts, names),
            _ => names.extend(type_name(item).map(str::to_string)),
        }
    }
}

fn type_name(node: &Node) -> Option<&str> {
    match node {
        Node::TypeAlias { name, .. }
        | Node::StructDef { name, .. }
        | Node::EnumDef { name, .. } => Some(name),
        _ => None,
    }
}

/// Is the type `name` written in `node`, where no type parameter has the name?
fn writes(node: &Node, name: &str) -> bool {
    if matches!(node, Node::FnDef(function, _) if function.type_params.iter().any(|t| t == name)) {
        return false;
    }
    let found = std::cell::Cell::new(false);
    let note = |ty: &TypeAnn| {
        each_name(ty.clone(), &|written| {
            found.set(found.get() || written == name);
            None
        })
    };
    let mut copy = node.clone();
    each_type(&mut copy, &note);
    walk(&mut copy, &mut |node| own_types(node, &note));
    found.get()
}

/// The value of a constant that a store can change, with nothing in it that has a name.
fn changeable(value: &Node, list: bool) -> bool {
    let whole = |node: &Node| match node {
        Node::Lit(literal, _) => !matches!(literal, Literal::Ident(_)),
        Node::Neg { .. } | Node::Paren(..) => true,
        Node::ArrayLit { .. } | Node::MapLit { .. } | Node::SetLit { .. } => true,
        _ => false,
    };
    let kind = match value {
        Node::ArrayLit { .. } => list,
        _ => matches!(
            value,
            Node::MapLit { .. } | Node::SetLit { .. } | Node::Lit(Literal::Str(_), _)
        ),
    };
    kind && !nerve_walk::any(value, &|node| !whole(node))
}

/// The type and the value that each use of a constant gives again, `None` for a constant that no
/// store changes.
pub(super) type Given = Option<Rc<(Option<TypeAnn>, Node)>>;

pub(super) fn given(ty: &Option<TypeAnn>, value: &Node) -> Given {
    let list = matches!(ty, Some(TypeAnn::Generic { .. }));
    changeable(value, list).then(|| Rc::new((ty.clone(), value.clone())))
}

/// The places of `node` that give a value on: it is bound, stored, returned or an argument.
fn gives(node: &mut Node) -> Vec<&mut Node> {
    match node {
        Node::Let { value, .. }
        | Node::Assign { value, .. }
        | Node::FieldAssign { value, .. }
        | Node::IndexAssign { value, .. }
        | Node::Return {
            value: Some(value), ..
        } => vec![value],
        Node::Call { args, .. } | Node::MethodCall { args, .. } => args.iter_mut().collect(),
        Node::StructLit { fields, .. } => fields.iter_mut().map(|f| &mut f.value).collect(),
        _ => Vec::new(),
    }
}

impl Walk<'_> {
    /// Write the value of a constant of `scope` again where `node` gives it on, and note a method
    /// call on a constant.
    pub(super) fn give(&mut self, node: &mut Node, scope: &Scope) {
        let given = |node: &Node| match node {
            Node::Lit(Literal::Ident(name), _) => scope.consts.get(name.as_str())?.clone(),
            _ => None,
        };
        if let Node::MethodCall { receiver, span, .. } = &*node {
            if let Some(name) = root(receiver).filter(|name| scope.consts.contains_key(*name)) {
                let at = (span.start(), span.end());
                self.on_const.insert(at, name.to_string());
            }
        }
        if let Node::Let { ann, value, .. } = node {
            if let (None, Some(constant)) = (&ann, given(value)) {
                ann.clone_from(&constant.0);
            }
        }
        for place in gives(node) {
            if let Some(constant) = given(place) {
                let at = place.span();
                *place = constant.1.clone();
                // The value stands here now: what is asked of the text is asked of this place.
                match place {
                    Node::Lit(_, span)
                    | Node::ArrayLit { span, .. }
                    | Node::MapLit { span, .. }
                    | Node::SetLit { span, .. } => *span = at,
                    _ => {}
                }
            }
        }
    }

    /// Write the target of each `type` of this block in the place of its name. The functions of
    /// the block are `lifted` from the number `from` on.
    pub(super) fn own_aliases(&mut self, statements: &mut [Node], from: usize) {
        for at in (0..statements.len()).rev() {
            let (before, rest) = statements.split_at_mut(at);
            let Some((
                Node::TypeAlias {
                    name, target, span, ..
                },
                rest,
            )) = rest.split_first_mut()
            else {
                continue;
            };
            let is_type = |node: &Node| {
                !matches!(node, Node::TypeAlias { .. }) && type_name(node) == Some(name)
            };
            if before.iter().chain(&*rest).any(is_type) {
                continue;
            }
            let inside = |node: &Node| nerve_walk::any(node, &is_type);
            let fault = if rest.iter().any(inside) {
                "is a `type` of this block and another type inside of it: give one another name"
            } else if !self.file_types.contains(name.as_str())
                && self.lifted[from..].iter().any(|node| {
                    writes(node, name)
                        && matches!(node, Node::FnDef(f, _) if f.body.iter().any(inside))
                })
            {
                "is a `type` of the function around, and a function inside has a type of that \
                 name too: give one another name"
            } else {
                let read = |ty: &TypeAnn| {
                    each_name(ty.clone(), &|written| {
                        (written == name.as_str()).then(|| target.clone())
                    })
                };
                let mut write = |node: &mut Node| walk(node, &mut |node| own_types(node, &read));
                rest.iter_mut().for_each(&mut write);
                // A line above reads a `type` of this name above it, else one of the file, else this.
                let above =
                    |node: &Node| matches!(node, Node::TypeAlias { name: n, .. } if n == name);
                if !before.iter().any(above) && before.iter().any(|node| writes(node, name)) {
                    let warning = format!(
                        "`{name}` is read above its `type` in this block: write the `type` first"
                    );
                    let place = (span.start(), span.end(), warning);
                    self.outer_types.insert(place);
                    if !self.file_types.contains(name.as_str()) {
                        before.iter_mut().for_each(write);
                    }
                }
                // A function inside of the block reads the file; without a type there, this one.
                if !self.file_types.contains(name.as_str()) {
                    for node in &mut self.lifted[from..] {
                        if writes(node, name) {
                            let warning = format!(
                                "`{name}` is a `type` of this function, and a function inside of \
                                 it reads it: declare it in the function inside or in the file"
                            );
                            self.outer_types.insert((span.start(), span.end(), warning));
                            each_type(node, &read);
                            walk(node, &mut |node| own_types(node, &read));
                        }
                    }
                }
                continue;
            };
            let message = format!("`{name}` {fault}");
            self.out.push((*span, "E2001", message));
        }
    }
}
