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

use super::{StructFieldTypes, canonical};
use crate::ast::{FnDefData, Node, Span, TypeAnn};
use crate::diagnostics::Diagnostic;

mod calls;
mod captured;
mod closed;
mod collections;
mod ends;
mod fit;
pub(super) mod foreign;
mod generic;
mod lists;
mod shared;
mod small_sum;
mod types;
pub(crate) mod wide;
mod width;
mod words;
pub(crate) use captured::Captured;
pub(crate) use fit::check_stored_consts;
use types::Ty;

/// The written type that a value goes to, and the words for the place.
#[derive(Clone, Copy)]
struct Want<'t> {
    ty: &'t TypeAnn,
    place: &'static str,
}

/// The one place that takes the handle of an aggregate for a number without another report.
const ELEMENT: &str = "an array element";

struct Bound {
    name: String,
    ty: Ty,
    /// The type stands in the source, so an assignment has to fit it.
    written: bool,
    /// The value, when the source fixes it: an immutable `let` that nothing assigns.
    constant: Option<foreign::Constant>,
}

struct Stores<'a> {
    fields: &'a StructFieldTypes,
    captured: &'a mut Captured,
    names: Vec<Bound>,
    /// The names that some statement of the function assigns.
    assigned: BTreeSet<String>,
    result: Option<TypeAnn>,
    open: Vec<String>, // the type parameters of the function
    /// The calls that give the length of a list.
    lengths: Vec<Span>,
    /// The reads of a list or a map whose value takes each 64-bit literal beside it.
    open_reads: Vec<Span>,
    /// The reads by a function of std that gives an `i64`, with the smaller type of their value.
    small_reads: Vec<(Span, TypeAnn)>,
    /// The counters of the loops around the statement that are an `i64`, by their place in `names`.
    counters: Vec<usize>,
    /// The last list without a written type that holds a `u64` and a signed element.
    mixed: Option<Span>,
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
    let mut stores = Stores {
        fields,
        captured,
        names: Vec::new(),
        assigned: foreign::assigned(&fd.body),
        result: fd.ret_type.as_ref().map(canonical),
        open: fd.type_params.clone(),
        lengths: Vec::new(),
        open_reads: Vec::new(),
        small_reads: Vec::new(),
        counters: Vec::new(),
        mixed: None,
        src,
        file,
        errs,
    };
    for param in &fd.params {
        stores.bind(&param.name, Ty::Is(canonical(&param.ty)), true);
    }
    stores.body(&fd.body);
}

impl Stores<'_> {
    fn bind(&mut self, name: &str, ty: Ty, written: bool) {
        self.names.push(Bound {
            name: name.to_string(),
            ty,
            written,
            constant: None,
        });
    }

    fn bound(&self, name: &str) -> Option<&Bound> {
        self.names.iter().rev().find(|bound| bound.name == name)
    }

    /// The statements of a function or closure: the last one gives the result.
    fn body(&mut self, stmts: &[Node]) {
        let result = self.result.clone();
        let want = result.as_ref().map(|ty| Want {
            ty,
            place: "the result",
        });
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
                self.node(cond, None);
                // Without an `else` the form has no value.
                let want = want.filter(|_| else_branch.is_some());
                let want = want.filter(|_| !self.reported(node.span()));
                let then = self.stmts(then_branch, want);
                return match else_branch {
                    Some(branch) => then.merge(self.stmts(branch, want)),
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
                    let place = "a tuple part";
                    let inner = parts.get(at).map(|ty| Want { ty, place });
                    let ty = self.node(element, inner);
                    if inner.is_none() {
                        self.wide_untyped(element, &ty, "a tuple part", true);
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
        self.check_end(node, want);
        self.fit(node, found, want)
    }

    /// Walk a statement or a plain value and give the type of its value.
    fn value(&mut self, node: &Node) -> Ty {
        match node {
            Node::Let {
                name,
                ann,
                value,
                mutable,
                ..
            } => {
                let ann = ann.as_ref().map(canonical);
                let want = ann.as_ref().map(|ty| Want {
                    ty,
                    place: "a variable",
                });
                let found = self.node(value, want);
                if let Some(ty) = &ann {
                    self.fit_list(name, ty, value);
                }
                if ann.is_none() {
                    self.mixed_arms(value);
                    self.wide_untyped(value, &found, "a variable without a written type", true);
                    self.mixed_list(value);
                }
                let high = types::above_i64(value);
                let found = if high { Ty::u64() } else { found.fixed() };
                // Read before the name is bound: `let x = x + 1` reads the outer `x`.
                let constant = self.fixed(name, ann.as_ref(), value, *mutable);
                let written = ann.is_some();
                self.bind(name, ann.map_or_else(|| found.free(), Ty::Is), written);
                self.names.last_mut().expect("the name just bound").constant = constant;
            }
            Node::LetTuple { names, value, .. } => {
                let of = self.node(value, None);
                for (at, name) in names.iter().enumerate() {
                    self.bind(name, of.part(at).free(), false);
                }
            }
            Node::Assign { name, value, .. } => {
                let target = self
                    .bound(name)
                    .map(|bound| (bound.written, bound.ty.clone()));
                let written = target.as_ref().filter(|(written, _)| *written);
                let found = self.store(value, written.map(|(_, ty)| ty.clone()), "a variable");
                // A name of a constant without a written type is an `i64`.
                match target.map(|(written, ty)| (written, ty.unmarked())) {
                    Some((false, Ty::Is(ty))) => self.untyped_name(value, &found, &ty),
                    Some((false, Ty::Int)) => self.wide_untyped(value, &found, "a variable", false),
                    _ => {}
                }
            }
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
                    self.store(value, result, "the result");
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
            } => {
                let (from, to) = (self.node(start, None), self.node(end, None));
                self.wide_range((start, &from), (end, &to));
                let ty = from.arith(to, true);
                let high = ty == Ty::High && [start, end].iter().any(|at| types::above_i64(at));
                let ty = if high { Ty::u64() } else { ty.counted() };
                self.count(var, start, ty, body);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let ty = self.node(collection, None).element();
                self.scope(var, ty, body);
            }
            Node::While { cond, body, .. } => {
                self.node(cond, None);
                self.stmts(body, None);
            }
            Node::Closure(data, _) => {
                let mark = self.names.len();
                let ret = data.ret_type.as_ref().map(canonical);
                let outer = std::mem::replace(&mut self.result, ret);
                for param in &data.params {
                    self.bind(&param.name, Ty::Is(canonical(&param.ty)), true);
                }
                self.body(&data.body);
                self.result = outer;
                self.names.truncate(mark);
            }
            Node::FnDef(fd, _) => {
                let (fields, captured) = (self.fields, &mut *self.captured);
                check_stored(fd, fields, captured, self.src, self.file, self.errs);
            }
            Node::Binary {
                op, left, right, ..
            } => {
                let (a, b) = (self.node(left, None), self.node(right, None));
                self.wide_operands(*op, [(left, &a), (right, &b)]);
                self.small_operands([(left, &a), (right, &b)]);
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
                return self.node(operand, None);
            }
            Node::As { expr, ty, span } => return self.cast_type(expr, ty, *span),
            Node::Print { args, .. } => self.printed(args),
            Node::Lit(literal, span) => {
                return types::literal(literal, *span, |name| {
                    self.bound(name).map(|bound| bound.ty.clone())
                });
            }
            other => {
                crate::type_checker::nerve_walk::for_each_child(other, &mut |child| {
                    self.node(child, None);
                });
                if matches!(other, Node::Not { .. } | Node::Logical { .. }) {
                    return Ty::Is(TypeAnn::ScalarBool);
                }
            }
        }
        Ty::Unknown
    }
}
