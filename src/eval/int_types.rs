// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The integer type of an expression, made explicit in the AST before a program runs.
//!
//! An integer travels as an untyped 64-bit value in both engines, and each engine finds the
//! signedness and the 8- or 16-bit width of an operand again from the shape of the operand. A
//! shape that an engine does not read (a field, a constant, the element of an array, a payload,
//! the value of an `if`, a generic result) compared signed and did not wrap: a silent wrong
//! value. This pass types every expression from its declarations and writes the type where the
//! engine loses it: `s.a > 5` becomes `(s.a as u64) > 5`. The tree evaluator and the lowering
//! run the same pass, so they agree.
//!
//! The rules: an operand of type `u64` makes the operation unsigned; the result of arithmetic on
//! 8- and 16-bit operands wraps at the widest of them, and a wider operand leaves it unwrapped; a
//! `let` without an annotation has the type of its value; an integer literal has the type that
//! its context gives.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ast::{FnDefData, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::operand_order::is_operand;
use crate::eval::sum_methods::Family;

mod bare_patterns;
mod branch_lists;
mod built_in_sums;
mod calls;
pub(in crate::eval) mod const_sign;
mod cut_numbers;
pub(crate) mod decls;
mod doubt;
mod evaluator;
mod float_neg;
pub(crate) mod float_payload;
mod floats;
pub(crate) mod generics;
mod imported_sums;
mod items;
mod keyed;
mod literal_elements;
mod lowering;
mod marks;
mod mixed;
mod names_at;
pub(crate) mod none_arm;
mod open_shifts;
mod ops;
mod other_struct;
mod patterns;
mod payload_owner;
mod places;
mod rebind;
mod shown;
mod signed_places;
mod std_statements;
mod ty;
pub(crate) mod unread_args;
mod variants;
mod vec_element;
mod wide_constants;
mod wide_counts;

pub(crate) use bare_patterns::qualified as with_qualified_patterns;
pub(crate) use cut_numbers::cut_numbers;
pub(crate) use decls::Numbers;
pub(super) use decls::{Declared, Decls, Schemas};
#[cfg(feature = "cross-module-imports")]
pub(crate) use decls::{numbers_of, variant_type};
pub(super) use evaluator::install_fns;
pub(super) use lowering::{elaborate_instance, table as lowering_table};
pub(crate) use mixed::{below_zero, first_sign::kept_signs, low_numbers::low_numbers};
pub(crate) use names_at::{NamesAt, names_at};
pub(crate) use other_struct::other_structs;
pub(crate) use patterns::starts_low;
pub(crate) use payload_owner::owners_types;
use rebind::Read;
pub(super) use rebind::normalize as keep_updates;
pub(crate) use ty::{Int, Ty, above_i64, arith, element, is_float, number_beside};
use ty::{int_of, payload};
pub(crate) use wide_counts::{Notes, WideCount, source_notes};

/// The engine that runs the module: each one reads the type of other operand shapes itself.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    Lowering,
    Evaluator,
    /// None: the pass writes no type, only the updates of `rebind`.
    Updates,
}

/// A name in scope.
#[derive(Clone)]
struct Bound {
    ty: Ty,
    /// The name holds the 64 bits of a payload (`float_payload`).
    payload: bool,
    /// A `let` made the payload of this name a float (`float_payload`); `true`: a fraction is
    /// written for it.
    converted: Option<bool>,
    /// The engine records the type under the name.
    seen: bool,
    /// A 32-bit value of the back end (`Typer::is_half`).
    half: bool,
    /// The build may hold the value as a constant (`wide_constants`).
    constant: bool,
    /// The back end holds a float of this name at the width of its type (`Typer::single`).
    single: bool,
    /// The `let` with an untyped literal: an assignment may still give the type.
    open: Option<Span>,
    /// The binding without a written type: a later use may still give it (`variants`).
    from: Option<variants::Binding>,
    /// The value is an `Option` and `ty` does not say so (`none_arm`).
    option: Option<Ty>,
    /// The `let` of a new or unsigned `Vec` without a written element (`vec_element`).
    vec: Option<Span>,
}

pub(super) struct Typer<'d> {
    decls: &'d dyn Decls,
    engine: Engine,
    names: HashMap<String, Vec<Bound>>,
    order: Vec<String>,
    /// Literal bindings that some assignment gives a `u64`.
    unsigned: HashSet<Span>,
    found: HashSet<Span>,
    /// Such `let`s whose name also gets another `Vec`: their elements keep the declared result.
    plain: HashSet<Span>,
    /// The `let` of a new `Vec` that a later value gives its element (`vec_element`).
    widened: HashMap<Span, TypeAnn>,
    /// An enum of the program has a number that is not the tag: a cast reads the number.
    numbered: bool,
    /// Each such enum in the record of a closure, which declares every field as an `i64`.
    captured: HashMap<(String, String), Ty>,
    /// The places of operands with a `let` of their own, and whether one is new.
    asked: HashMap<Span, TypeAnn>,
    again: bool,
    notes: Notes,
    /// The declared result of the function.
    result: Option<TypeAnn>,
    /// An 8- or 16-bit type occurs.
    narrow: bool,
    changed: bool,
    /// Who reads the value of the node that is typed next?
    kept: Read,
    /// What the module gives another value (`doubt::stores`).
    stores: BTreeSet<String>,
    /// No append (`std_statements`), or no store in a fixed array, is written here (`rebind`).
    inside: bool,
    no_store: bool,
    variants: variants::Wanted,
    none: none_arm::State,
    mixed: mixed::State,
    float: float_payload::State,
    /// A tuple of one element occurs (`one_tuple`).
    ones: bool,
    /// The patterns that got their enum, by the span of the arm (`bare_patterns`).
    owned: BTreeMap<(usize, usize), Pattern>,
    /// The calls that got a built-in enum, by their span (`built_in_sums`).
    built_in: BTreeMap<(usize, usize), String>,
    /// The places of matched values with another struct than their pattern (`other_struct`).
    other_structs: BTreeSet<(usize, usize)>,
}

/// The module with every lost integer type written out, and whether an 8- or 16-bit type
/// occurs in it. `None` when the engine reads every type of the module as it is.
fn elaborate(module: &Module, mut typer: Typer) -> (Option<Module>, bool) {
    typer.stores = doubt::stores(module, typer.engine);
    let typed = typer.items(module);
    if typed.is_empty() {
        return (None, typer.narrow);
    }
    let mut out = module.clone();
    for (at, item) in typed {
        out.items[at] = item;
    }
    (Some(out), typer.narrow)
}

impl<'d> Typer<'d> {
    fn new(decls: &'d dyn Decls, engine: Engine) -> Self {
        Typer {
            decls,
            engine,
            names: HashMap::new(),
            order: Vec::new(),
            unsigned: HashSet::new(),
            found: HashSet::new(),
            plain: HashSet::new(),
            widened: HashMap::new(),
            numbered: decls.has_numbers(),
            captured: HashMap::new(),
            asked: HashMap::new(),
            again: false,
            notes: Notes::default(),
            result: None,
            narrow: false,
            changed: false,
            kept: Read::Value,
            stores: Default::default(),
            inside: false,
            no_store: false,
            variants: variants::Wanted::default(),
            none: none_arm::State::default(),
            mixed: Default::default(),
            float: Default::default(),
            ones: false,
            owned: BTreeMap::new(),
            built_in: BTreeMap::new(),
            other_structs: BTreeSet::new(),
        }
    }

    fn function(&mut self, fd: &mut FnDefData) {
        // An assignment may show that a literal binding is a `u64`: then type the body again.
        self.unsigned.clear();
        self.mixed.marks.start(&fd.body);
        self.plain.clear();
        self.widened.clear();
        self.no_store = rebind::open_end(&fd.body);
        self.asked.clear();
        self.result = fd.ret_type.as_ref().map(|ty| self.decls.resolve(ty));
        let result = self.start_function();
        loop {
            let mut body = fd.body.clone();
            let known = self.variants.pass();
            let mark = self.order.len();
            for param in &fd.params {
                let ty = Ty::Is(self.decls.resolve(&param.ty));
                let half = matches!(ty.int(), Some(Int::Half(_)));
                self.bind(&param.name, ty, true);
                self.mark(&param.name, |bound| {
                    (bound.half, bound.single) = (half, true)
                });
            }
            let ty = self.stmts(&mut body, Read::Caller, result.as_ref());
            if let Some(last) = body.last_mut() {
                self.store_result(last, &ty);
                // The back end rounds the value of a `return`, and of a last expression that is
                // no `if`, `match` or block.
                if let (false, Some(place)) = (Self::ends(last).is_empty(), self.result.clone()) {
                    self.rounded(last, &ty, &place);
                }
            }
            self.close(mark);
            let again = std::mem::take(&mut self.again) || !self.variants.settled(known);
            self.found.retain(|of| !self.mixed.marks.signed(of));
            if !again && self.found.is_subset(&self.unsigned) {
                self.found.clear();
                self.report_refused();
                self.end_body(&mut body);
                fd.body = body;
                return;
            }
            self.unsigned.extend(self.found.drain());
        }
    }

    fn bind(&mut self, name: &str, ty: Ty, seen: bool) {
        // A literal keeps its open type under the name of an operand only.
        let ty = if is_operand(name) { ty } else { ty.or_i64() };
        self.note(&ty);
        let bound = Bound {
            ty,
            seen,
            half: false,
            constant: false,
            single: false,
            open: None,
            from: None,
            option: None,
            vec: None,
            payload: false,
            converted: None,
        };
        self.names.entry(name.to_string()).or_default().push(bound);
        self.order.push(name.to_string());
    }

    fn mark(&mut self, name: &str, set: impl FnOnce(&mut Bound)) {
        if let Some(bound) = self.names.get_mut(name).and_then(|stack| stack.last_mut()) {
            set(bound);
        }
    }

    fn close(&mut self, mark: usize) {
        for name in self.order.split_off(mark) {
            if let Some(stack) = self.names.get_mut(&name) {
                stack.pop();
            }
        }
    }

    fn bound(&self, name: &str) -> Option<&Bound> {
        self.names.get(name)?.last()
    }

    fn note(&mut self, ty: &Ty) {
        self.narrow |= matches!(ty.int(), Some(Int::Narrow(_)));
    }

    /// The type of the value of a statement list at a place of type `want`; `kept`: who reads it.
    fn stmts(&mut self, stmts: &mut [Node], kept: Read, want: Option<&TypeAnn>) -> Ty {
        let mark = self.order.len();
        let end = stmts.len();
        let mut last = Ty::No;
        let mut diverges = false;
        for at in 0..end {
            let is_last = at + 1 == end;
            self.kept = if is_last { kept } else { Read::Nobody };
            let (stmt, rest) = stmts[at..].split_at_mut(1);
            last = self.at(&mut stmt[0], want.filter(|_| is_last));
            self.carry_wide(&mut stmt[0], rest);
            diverges |= last == Ty::Never;
        }
        self.close(mark);
        if diverges { Ty::Never } else { last }
    }

    /// Type `node` at a place that no written type gives.
    fn expr(&mut self, node: &mut Node) -> Ty {
        self.at(node, None)
    }

    /// Type `node`, and write each type that the engine does not read below it. `want` is the
    /// written type of its place: it decides a name that a function and a variant have.
    fn at(&mut self, node: &mut Node, want: Option<&TypeAnn>) -> Ty {
        let kept = std::mem::replace(&mut self.kept, Read::Value);
        if kept != Read::Value && self.engine == Engine::Updates {
            rebind::bare(node);
        }
        let (inside, no_store) = (self.inside, self.no_store);
        self.no_store |= self.engine == Engine::Updates && rebind::no_store(node);
        self.inside |= std_statements::holds(node);
        self.place_sum(node, want);
        let mut ty = match node {
            Node::Let { .. } => self.let_stmt(node),
            Node::Binary { .. } => self.binary(node),
            Node::Bitwise { .. } => self.bitwise(node),
            Node::Call { .. } => self.call(node, want),
            Node::MethodCall { .. } => self.method(node),
            Node::Match { .. } => self.match_expr(node, kept, want),
            Node::If { .. } => self.if_expr(node, kept, want),
            Node::Neg { .. } | Node::BitNot { .. } => self.unary(node),
            Node::IndexAssign { .. } | Node::FieldAssign { .. } => self.set(node),
            Node::Print { args, .. } => self.print(args),
            _ => self.other(node, kept, want),
        };
        (self.inside, self.no_store) = (inside, no_store);
        self.keep_options(node);
        ty = self.sum_value(node).unwrap_or(ty);
        self.payload_after(node, &mut ty, want);
        self.settle_joined(node, &ty);
        if kept != Read::Value {
            self.keep_update(node, kept);
        }
        self.note(&ty);
        if let Some(want) = want {
            self.meet(node, &ty, want);
            self.meet_sum(node, &ty, want);
        }
        ty
    }

    fn other(&mut self, node: &mut Node, kept: Read, want: Option<&TypeAnn>) -> Ty {
        self.note_names(node);
        match node {
            Node::Lit(literal, span) => self.literal(literal, *span),
            Node::Paren(inner, _) => self.at(inner, want),
            Node::Ref { inner, .. } => self.at(inner, want.map(variants::target)),
            Node::As { .. } => self.cast_expr(node),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => {
                self.stmts(stmts, kept, want)
            }
            Node::Logical { left, right, .. } => {
                self.whole(left);
                self.whole(right);
                Ty::No
            }
            Node::Not { operand, .. } => {
                self.whole(operand);
                Ty::No
            }
            Node::While { cond, body, .. } => {
                self.whole(cond);
                self.stmts(body, Read::Nobody, None);
                Ty::No
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                let ty = self.bounds(start, end);
                let ty = patterns::counter(start, ty);
                self.count_wide(start);
                self.loop_body(var, ty, body, None)
            }
            Node::ForEach { .. } => self.for_each(node),
            Node::Closure(data, _) => self.closure(data),
            Node::LetTuple { .. } => self.let_tuple(node),
            Node::Assign { name, value, .. } => self.assign(name, value),
            Node::Const {
                ty: Some(place),
                value,
                ..
            } => self.constant(value, place),
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.kept = Read::Caller;
                    let result = self.variants.result.clone();
                    let ty = self.at(value, result.as_ref());
                    self.store_result(value, &ty);
                }
                Ty::Never
            }
            Node::Break { .. } | Node::Continue { .. } => Ty::Never,
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let wanted = want.and_then(|want| variants::tuple_with(field, want));
                let owner = self.at(receiver, wanted.as_ref());
                let ty = self.field(&owner, field);
                if let (Engine::Lowering, Ty::Is(tuple @ TypeAnn::Tuple { .. })) =
                    (self.engine, owner.or_i64())
                {
                    if ty != Ty::No {
                        self.cast(receiver, &tuple);
                    }
                }
                ty
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let wanted = want.map(variants::list_of);
                let of = self.at(receiver, wanted.as_ref());
                self.expr(index);
                element(of)
            }
            Node::SliceRange {
                receiver,
                start,
                end,
                ..
            } => {
                self.expr(start);
                self.expr(end);
                self.expr(receiver)
            }
            Node::Try {
                inner, is_option, ..
            } => {
                let family = if *is_option {
                    Family::Option
                } else {
                    Family::Result
                };
                payload(&self.at(inner, Some(&variants::sum(family))), 0)
            }
            Node::StructLit { name, fields, .. } => self.struct_lit(name, fields),
            Node::Tuple { .. }
            | Node::ArrayLit { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. } => self.collection(node, want),
            _ => {
                for child in super::closures::node_children_mut(node) {
                    self.expr(child);
                }
                Ty::No
            }
        }
    }
}
