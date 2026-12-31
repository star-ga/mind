// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2036 and E2001: a value fits the written type of the place that it goes to.
//!
//! An element, a field, an argument, a part, a variable or a result with a written type keeps the
//! low bits of what is stored. A text, a struct or a list travels as a handle, so an element of a
//! number type would keep a piece of an address; an `i64` in a 32-bit place would lose its high
//! half. This pass types each value from its declarations and compares the TYPE with the place,
//! whatever the form of the value is. A value without a known type is admitted.

use std::collections::BTreeSet;

use super::{StructFieldTypes, call_signature, canonical};
use crate::ast::{FnDefData, Node, Span, TypeAnn};
use crate::diagnostics::Diagnostic;
use crate::type_checker::binop_display;

mod addresses;
mod calls;
mod captured;
mod closed;
mod collections;
mod ends;
mod fit;
pub(super) mod foreign;
pub(super) mod generic;
mod gives;
mod keyed;
mod kinds;
mod lists;
mod names;
mod number_result;
mod operators;
mod parts;
pub(crate) mod range;
mod scope;
mod shared;
mod small_sum;
mod static_call;
mod status;
mod steps;
mod two_signs;
mod types;
mod uses;
mod whole;
pub(crate) mod wide;
mod width;
mod words;
pub(crate) use captured::Captured;
pub(crate) use fit::check_stored_consts;
use scope::{Bound, Names};
use types::Ty;

/// The written type that a value goes to, and the words for the place.
#[derive(Clone, Copy)]
struct Want<'t> {
    ty: &'t TypeAnn,
    place: &'static str,
}

/// What a function gives.
const RESULT: &str = "the result";
/// The one place that takes the handle of an aggregate for a number with no other report.
const ELEMENT: &str = "an array element";
/// A part of a tuple that the source writes out.
const TUPLE_PART: &str = "a tuple part";
/// The payload of an `Option` or a `Result` that is one.
const PART: &str = "a part of an array element";

struct Stores<'a> {
    fields: &'a StructFieldTypes,
    captured: &'a mut Captured,
    names: Names,
    /// The names that some statement of the function assigns.
    assigned: BTreeSet<String>,
    result: Option<TypeAnn>,
    open: Vec<String>,  // its type parameters
    lengths: Vec<Span>, // the calls that give the length of a list
    /// The reads of a list or a map whose value takes each 64-bit literal beside it.
    open_reads: Vec<Span>,
    /// The reads by a function of std that gives an `i64`, with the smaller type of their value.
    small_reads: Vec<(Span, TypeAnn)>,
    given: Vec<Span>, // the calls whose value a map or a set gives
    held: Vec<Span>,  // the arguments that a function of std takes as words
    /// The counters of the loops around the statement that are an `i64`, by their place in `names`.
    counters: Vec<usize>,
    /// The walk reads each counter as the `i64` that it is (`whole`).
    counted: bool,
    /// The last list without a written type that holds a `u64` and a signed element.
    mixed: Option<Span>,
    /// The head of the last `if` or `match` whose arms have two integer types.
    widened: Option<Span>,
    src: &'a str,
    file: Option<&'a str>,
    errs: &'a mut Vec<Diagnostic>,
}

/// Report each value in the body of `fd` that does not fit the written type of its place.
pub(crate) fn check_stored(
    fd: &FnDefData,
    fields: &StructFieldTypes,
    captured: &mut Captured,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    let own = generic::apart(fd);
    let fd = own.as_ref().unwrap_or(fd);
    let outer = std::mem::replace(&mut captured.uses, uses::Uses::of(&fd.body));
    let mut stores = Stores {
        fields,
        captured,
        names: Names::default(),
        assigned: foreign::assigned(&fd.body),
        result: fd.ret_type.as_ref().map(canonical),
        open: fd.type_params.clone(),
        lengths: Vec::new(),
        open_reads: Vec::new(),
        small_reads: Vec::new(),
        given: Vec::new(),
        held: Vec::new(),
        counters: Vec::new(),
        counted: false,
        mixed: None,
        widened: None,
        src,
        file,
        errs,
    };
    for param in &fd.params {
        stores.bind(&param.name, Ty::Is(canonical(&param.ty)), true);
    }
    stores.body(&fd.body);
    stores.captured.uses = outer;
}

impl Stores<'_> {
    /// The statements of a function or closure: the last one gives the result.
    fn body(&mut self, stmts: &[Node]) {
        let result = self.result.clone();
        let want = result.as_ref().map(|ty| Want { ty, place: RESULT });
        self.stmts(stmts, want);
    }

    fn stmts(&mut self, stmts: &[Node], want: Option<Want>) -> Ty {
        let mark = self.names.len();
        // A function inside of a body hides the outer one of its name, also above its own place.
        for stmt in stmts {
            if let Node::FnDef(fd, _) = stmt {
                self.bind(&fd.name, Ty::Unknown, false);
            }
        }
        let mut ty = Ty::Unknown;
        for (at, stmt) in stmts.iter().enumerate() {
            let last = at + 1 == stmts.len();
            ty = self.node(stmt, want.filter(|_| last));
        }
        self.names.truncate(mark);
        ty
    }

    /// Check `node` against `want` and everything below it against its own places.
    fn node(&mut self, node: &Node, want: Option<Want>) -> Ty {
        // The forms that hand their place on to the values inside of them.
        match node {
            Node::Paren(inner, _) => return self.node(inner, want),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                return self.stmts(stmts, want);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                // A pass gives all parts of its statement one place, the source never does.
                let made = else_branch.is_none() && cond.span() == node.span();
                if made && matches!(then_branch.last(), Some(Node::Assign { .. })) {
                    self.closed_loop(cond, then_branch);
                    return Ty::Unknown;
                }
                self.condition(cond);
                // Without an `else` the form has no value.
                let want = want.filter(|_| else_branch.is_some());
                let want = want.filter(|_| !self.reported(node.span()));
                let then = self.stmts(then_branch, want);
                return match else_branch {
                    Some(branch) => {
                        let other = self.stmts(branch, want);
                        self.either(cond, then, other)
                    }
                    None => Ty::Unknown,
                };
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let of = self.node(scrutinee, None);
                let want = want.filter(|_| !self.reported(node.span()));
                return self.arms(arms, (scrutinee, &of), want);
            }
            Node::ArrayLit { elements, .. } => return self.array_lit(node, elements, want),
            Node::Tuple { elements, .. } => {
                let parts: &[TypeAnn] = match want.map(|want| want.ty) {
                    Some(TypeAnn::Tuple { elements }) => elements,
                    _ => &[],
                };
                let mut types = Vec::with_capacity(elements.len());
                for (at, element) in elements.iter().enumerate() {
                    let place = TUPLE_PART;
                    let inner = parts.get(at).map(|ty| Want { ty, place });
                    let ty = self.node(element, inner);
                    if inner.is_none() {
                        self.wide_untyped(element, &ty, TUPLE_PART, true);
                    }
                    let high = types::above_i64(element);
                    let ty = if high { Ty::u64() } else { ty.fixed() };
                    types.push(ty.ann());
                }
                return self.fit(node, Ty::Is(TypeAnn::Tuple { elements: types }), want);
            }
            Node::MapLit { .. } | Node::SetLit { .. } => {
                let found = self.braces(node, want);
                return self.fit(node, found, want);
            }
            Node::Call { callee, args, span } => {
                let found = self.call(callee, args, *span, want);
                let found = self.of_numbers((callee, args, *span), found, want);
                return self.fit(node, found, want);
            }
            _ => {}
        }
        let found = self.value(node);
        let want = self.check_end(node, want);
        self.fit(node, found, want)
    }

    /// Walk a statement or a plain value and give the type of its value.
    fn value(&mut self, node: &Node) -> Ty {
        match node {
            Node::Let { .. } | Node::LetTuple { .. } | Node::Assign { .. } => self.named(node),
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                self.index_store(receiver, index, value);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                let of = self.node(receiver, None);
                self.store(value, Some(of.field(field, self.fields)), "a field");
            }
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    let result = self.result.clone().map(Ty::Is);
                    let found = self.store(value, result, RESULT);
                    self.given_status(value, &found);
                }
                return Ty::Never;
            }
            Node::StructLit { name, fields, span } => {
                return self.struct_lit(name, fields, *span);
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } => {
                return self.method(receiver, method, args, *span);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => self.range(var, (start, end), body),
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.each(var, collection, body);
            }
            Node::Assert { cond, .. } => {
                self.condition(cond);
            }
            Node::While { cond, body, .. } => {
                self.condition(cond);
                self.stmts(body, None);
            }
            Node::Closure(data, _) => self.closure(data),
            Node::FnDef(fd, _) => {
                let (fields, captured) = (self.fields, &mut *self.captured);
                check_stored(fd, fields, captured, self.src, self.file, self.errs);
            }
            Node::Binary {
                op, left, right, ..
            } => {
                let ((a, b), whole) = self.both_sides(left, right);
                let sides = [(&**left, &whole[0]), (&**right, &whole[1])];
                self.below_zero(*op, sides);
                self.wide_operands(*op, sides);
                // `n - 1 - i` calculates `n - 1` in the type of the bounds, as each release did.
                self.small_operands([(&**left, &a), (&**right, &b)]);
                self.bytes_operand(binop_display(op), node.span(), &sides);
                self.text_beside_number(*op, sides);
                if gives::calculates(*op) {
                    self.beside_number(sides);
                }
                return a.binary(op, b);
            }
            Node::Bitwise {
                op, left, right, ..
            } => return self.bits(op, left, right),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let of = self.node(receiver, None);
                return self.field(&of, field);
            }
            Node::IndexAccess {
                receiver, index, ..
            } => return self.read_element(receiver, index),
            Node::Neg { operand, .. } if self.smallest(operand) => {
                return match &**operand {
                    Node::As { ty, .. } => Ty::Is(canonical(ty)),
                    _ => Ty::High,
                };
            }
            Node::Neg { operand, .. } | Node::BitNot { operand, .. } => {
                let found = self.node(operand, None);
                let symbol = if matches!(node, Node::Neg { .. }) {
                    "-"
                } else {
                    "~"
                };
                self.bytes_operand(symbol, node.span(), &[(operand, &found)]);
                return found;
            }
            Node::As { expr, ty, span } => return self.cast_type(expr, ty, *span),
            Node::Print { args, .. } => self.printed(args),
            Node::Lit(literal, span) => {
                return types::literal(literal, *span, |name| {
                    let whole = |bound: &Bound| bound.whole().filter(|_| self.counted).cloned();
                    self.bound(name)
                        .map(|bound| whole(bound).unwrap_or_else(|| bound.ty.clone()))
                });
            }
            other => {
                let truth = matches!(other, Node::Not { .. } | Node::Logical { .. });
                crate::type_checker::nerve_walk::for_each_child(other, &mut |child| {
                    match truth {
                        true => self.condition(child),
                        false => self.node(child, None),
                    };
                });
                if truth {
                    return Ty::Is(TypeAnn::ScalarBool);
                }
            }
        }
        Ty::Unknown
    }
}
