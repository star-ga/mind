// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The empty value of a result that is no number, at each end of a function that gives none.
//!
//! The lowering and the evaluator have a 0 for such an end (`closed_ends`). A 0 is no text, no
//! list and no record: the caller read the address 0. [`close`] writes the value that the warning
//! promises: `""`, an empty list, `None`, the first variant of an enum, and a record, a tuple or
//! a fixed array of empty parts. A type that has none keeps its end, and [`Closed::refused`]
//! names the place: a `Result`, a reference, an enum whose first variant holds a payload.

mod value;

use std::collections::BTreeSet;

use super::closed_ends::{Look, bare};
use super::walk::Walk;
use super::{End, Facts, at};
use crate::ast::{FnDefData, Module, Node, Span, StructLitField};
use crate::eval::closures::{node_children_mut, node_children_ref};
use crate::eval::lower::collection_result::functions;
use value::{Empty, Types, is_zero};

/// The reason of the refusal, as the lowering names it.
pub(crate) const NO_EMPTY_VALUE: &str = "function that can come to its end without a value and \
     whose result type has no empty value: end it with `return <value>;`";

pub(crate) struct Closed {
    /// The module with its empty values, where one was written.
    pub(crate) module: Option<Module>,
    /// The end of a function whose result type has no empty value.
    pub(crate) refused: Option<Span>,
}

type Open = BTreeSet<(usize, usize)>;

pub(crate) fn close(module: &Module) -> Closed {
    let mut closed = Closed {
        module: None,
        refused: None,
    };
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let untyped = defs.iter().filter(|(_, def)| def.ret_type.is_none());
    let untyped: BTreeSet<String> = untyped.map(|(name, _)| name.clone()).collect();
    let look = Look {
        untyped: &untyped,
        lowered: false,
    };
    let may = |def: &FnDefData| {
        def.ret_type.as_ref().is_some_and(|ty| !is_zero(ty))
            && (look.may_leave(&def.body, None) || shows_open(&def.body))
    };
    if !defs.iter().any(|(_, def)| may(def)) {
        return closed;
    }
    let facts = Facts::of(module);
    let types = Types::of(module, &facts);
    let mut ends = Vec::new();
    for (_, def) in &defs {
        let ty = def.ret_type.as_ref().filter(|ty| facts.has_value(ty));
        let open = ty.filter(|_| may(def)).and_then(|ty| {
            let (end, open) = Walk::ways(&facts, def);
            let gives_all = end != End::Unit && !def.body.iter().any(returns_nothing);
            (!gives_all).then(|| (ty, open.into_iter().map(at).collect::<Open>()))
        });
        let given = open.map(|(ty, open)| (types.empty(ty, &def.type_params), open));
        ends.push(match given {
            Some((Empty::Value(value), open)) => Some((value, open)),
            Some((Empty::Nothing, _)) => {
                let last = def.body.last().map_or(Span::new(0, 0), Node::span);
                closed.refused.get_or_insert(last);
                None
            }
            Some((Empty::Zero, _)) | None => None,
        });
    }
    if ends.iter().any(Option::is_some) {
        let mut written = module.clone();
        items(&mut written.items, &mut ends.into_iter());
        closed.module = Some(written);
    }
    closed
}

/// Does the text of `stmts` show an end that `Look` does not ask for: an `if` without `else`, a
/// `return;`, a list with no statement?
fn shows_open(stmts: &[Node]) -> bool {
    stmts.is_empty() || stmts.iter().any(returns_nothing) || stmts.last().is_some_and(open_form)
}

fn open_form(last: &Node) -> bool {
    match last {
        Node::Paren(inner, _) => open_form(inner),
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => shows_open(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            (else_branch.as_ref()).is_none_or(|other| shows_open(other) || shows_open(then_branch))
        }
        Node::Match { arms, .. } => arms.iter().any(|arm| open_form(&arm.body)),
        _ => false,
    }
}

/// Does a `return;` stand in `node`? A closure has its own result.
fn returns_nothing(node: &Node) -> bool {
    match node {
        Node::Closure(..) | Node::FnDef(..) => false,
        Node::Return { value: None, .. } => true,
        _ => node_children_ref(node).into_iter().any(returns_nothing),
    }
}

/// The functions stand in `items` as `functions` lists them, and `ends` has one entry for each.
fn items(items_: &mut [Node], ends: &mut impl Iterator<Item = Option<(Node, Open)>>) {
    for item in items_ {
        match item {
            Node::FnDef(def, span) => {
                if let Some(Some((value, open))) = ends.next() {
                    let end = Span::new(span.end(), span.end());
                    write(&mut def.body, &open, &value, end);
                    def.body.iter_mut().for_each(|node| returns(node, &value));
                }
            }
            Node::Block { stmts, .. } => items(stmts, ends),
            Node::ImplBlock { methods, .. } => items(methods, ends),
            _ => {}
        }
    }
}

/// Write `value` behind the last statement of `stmts`, or of the ways inside of it.
fn write(stmts: &mut Vec<Node>, open: &Open, value: &Node, end: Span) {
    match stmts.last_mut().map(bare) {
        None => stmts.push(placed(value, end)),
        Some(last) if open.contains(&at(last.span())) || matches!(last, Node::While { .. }) => {
            let end = Span::new(last.span().end(), last.span().end());
            stmts.push(placed(value, end));
        }
        Some(last) => within(last, open, value),
    }
}

fn within(last: &mut Node, open: &Open, value: &Node) {
    let end = Span::new(last.span().end(), last.span().end());
    match last {
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
            write(stmts, open, value, end);
        }
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            write(then_branch, open, value, end);
            write(else_branch.get_or_insert_default(), open, value, end);
        }
        Node::Match { arms, .. } => {
            for arm in arms {
                let form = bare(&mut arm.body);
                let span = form.span();
                if open.contains(&at(span)) {
                    let stmts = vec![form.clone(), placed(value, span)];
                    *form = Node::Block { stmts, span };
                } else {
                    within(form, open, value);
                }
            }
        }
        _ => {}
    }
}

/// `return;` gives `value`.
fn returns(node: &mut Node, value: &Node) {
    match node {
        Node::Closure(..) | Node::FnDef(..) => return,
        Node::Return { value: none, span } if none.is_none() => {
            *none = Some(Box::new(placed(value, *span)));
        }
        _ => {}
    }
    let parts = node_children_mut(node).into_iter();
    parts.for_each(|part| returns(part, value));
}

/// `value` with each of its parts at `span`: the lowering names no place that is not in the text.
fn placed(value: &Node, span: Span) -> Node {
    let list = |parts: &[Node]| parts.iter().map(|part| placed(part, span)).collect();
    match value {
        Node::Lit(literal, _) => Node::Lit(literal.clone(), span),
        Node::Tuple { elements, .. } => Node::Tuple {
            elements: list(elements),
            span,
        },
        Node::ArrayLit { elements, .. } => Node::ArrayLit {
            elements: list(elements),
            span,
        },
        Node::StructLit { name, fields, .. } => {
            let fields = fields.iter().map(|field| StructLitField {
                name: field.name.clone(),
                value: placed(&field.value, span),
                span,
            });
            Node::StructLit {
                name: name.clone(),
                fields: fields.collect(),
                span,
            }
        }
        Node::Call { callee, args, .. } => Node::Call {
            callee: callee.clone(),
            args: list(args),
            span,
        },
        other => other.clone(),
    }
}
