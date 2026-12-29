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

use std::collections::BTreeSet;

use super::closed_ends::{Look, bare};
use super::walk::Walk;
use super::{End, Facts, at};
use crate::ast::{FnDefData, Literal, Module, Node, Span, StructLitField, TypeAnn};
use crate::eval::closures::{node_children_mut, node_children_ref};
use crate::eval::lower::collection_result::functions;

/// The longest fixed array that is written as a literal of empty parts.
const LONGEST: u32 = 4096;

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

/// What stands at an open end of a type.
enum Empty {
    Value(Node),
    /// The 0 of the lowering is right, or nothing here says what the type is.
    Zero,
    Nothing,
}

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
    let mut ends = Vec::new();
    for (_, def) in &defs {
        let ty = def.ret_type.as_ref().filter(|ty| facts.has_value(ty));
        let open = ty.filter(|_| may(def)).and_then(|ty| {
            let (end, open) = Walk::ways(&facts, def);
            let open: Open = open.into_iter().map(at).collect();
            let gives_all = end != End::Unit && !def.body.iter().any(returns_nothing);
            (!gives_all).then_some((ty, open))
        });
        ends.push(
            match open.map(|(ty, open)| (empty(&facts, ty, &mut Vec::new()), open)) {
                Some((Empty::Value(value), open)) => Some((value, open)),
                Some((Empty::Nothing, _)) => {
                    let last = def.body.last().map_or(Span::new(0, 0), Node::span);
                    closed.refused.get_or_insert(last);
                    None
                }
                _ => None,
            },
        );
    }
    if ends.iter().any(Option::is_some) {
        let mut written = module.clone();
        items(&mut written.items, &mut ends.into_iter());
        closed.module = Some(written);
    }
    closed
}

/// A result that the 0 of the lowering is right for.
fn is_zero(ty: &TypeAnn) -> bool {
    matches!(
        ty,
        TypeAnn::ScalarI32
            | TypeAnn::ScalarI64
            | TypeAnn::ScalarU32
            | TypeAnn::ScalarF64
            | TypeAnn::ScalarBool
    )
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

fn empty<'a>(facts: &Facts<'a>, ty: &TypeAnn, around: &mut Vec<String>) -> Empty {
    let zero = |literal| Empty::Value(Node::Lit(literal, Span::new(0, 0)));
    match facts.resolve(ty) {
        TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => zero(Literal::Float(0.0)),
        ty if is_zero(ty) => zero(Literal::Int(0)),
        TypeAnn::Slice { .. } | TypeAnn::Ref { .. } => Empty::Nothing,
        TypeAnn::Tuple { elements } => {
            let parts = elements.iter().map(|ty| part(facts, ty, around));
            let Some(elements) = parts.collect() else {
                return Empty::Nothing;
            };
            let span = Span::new(0, 0);
            Empty::Value(Node::Tuple { elements, span })
        }
        TypeAnn::Array { element, length } => match part(facts, element, around) {
            Some(value) if *length <= LONGEST => Empty::Value(Node::ArrayLit {
                elements: vec![value; *length as usize],
                span: Span::new(0, 0),
            }),
            _ => Empty::Nothing,
        },
        TypeAnn::Generic { name, .. } => match name.as_str() {
            "Option" => zero(Literal::Ident("None".into())),
            "Vec" => empty_list(facts),
            "array" => Empty::Value(Node::ArrayLit {
                elements: Vec::new(),
                span: Span::new(0, 0),
            }),
            "Result" => Empty::Nothing,
            _ => Empty::Zero,
        },
        TypeAnn::Named(name) => named(facts, name, around),
        _ => Empty::Zero,
    }
}

/// The empty value of a part. The place of a part has a type, so a 0 of an integer is right there.
fn part(facts: &Facts<'_>, ty: &TypeAnn, around: &mut Vec<String>) -> Option<Node> {
    match empty(facts, ty, around) {
        Empty::Value(value) => Some(value),
        Empty::Zero if holds_zero(facts, ty) => Some(Node::Lit(Literal::Int(0), Span::new(0, 0))),
        Empty::Zero | Empty::Nothing => None,
    }
}

/// Is a 0 a value of `ty`: an integer with a written width?
fn holds_zero(facts: &Facts<'_>, ty: &TypeAnn) -> bool {
    let TypeAnn::Named(name) = facts.resolve(ty) else {
        return false;
    };
    let width = |sign| {
        name.strip_prefix(sign)
            .is_some_and(|bits: &str| matches!(bits, "8" | "16" | "32" | "64" | "size"))
    };
    width('i') || width('u')
}

fn named(facts: &Facts<'_>, name: &str, around: &mut Vec<String>) -> Empty {
    let first = facts.variants.iter().find(|(of, _)| *of == name);
    if let Some((_, first)) = first {
        if !first.payload.is_empty() {
            return Empty::Nothing;
        }
        let path = format!("{name}::{}", first.name);
        return Empty::Value(Node::Lit(Literal::Ident(path), Span::new(0, 0)));
    }
    match name {
        "String" => return Empty::Value(Node::Lit(Literal::Str(String::new()), Span::new(0, 0))),
        "Vec" => return empty_list(facts),
        "f32" | "f64" => return Empty::Value(Node::Lit(Literal::Float(0.0), Span::new(0, 0))),
        _ => {}
    }
    let fields = facts.fields.range((name, "")..);
    let fields: Vec<_> = fields.take_while(|((of, _), _)| *of == name).collect();
    if fields.is_empty() {
        return Empty::Zero;
    }
    // A record in itself has no end.
    if around.iter().any(|outer| outer == name) {
        return Empty::Nothing;
    }
    around.push(name.to_string());
    let given = fields.into_iter().map(|((_, field), ty)| {
        let (value, span) = (part(facts, ty, around)?, Span::new(0, 0));
        let name = field.to_string();
        Some(StructLitField { name, value, span })
    });
    let given: Option<Vec<_>> = given.collect();
    around.pop();
    match given {
        Some(fields) => Empty::Value(Node::StructLit {
            name: name.to_string(),
            fields,
            span: Span::new(0, 0),
        }),
        None => Empty::Nothing,
    }
}

/// `vec_new()`: only a program that imports `std.vec` has the type.
fn empty_list(_: &Facts<'_>) -> Empty {
    Empty::Value(Node::Call {
        callee: "vec_new".into(),
        args: Vec::new(),
        span: Span::new(0, 0),
    })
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
