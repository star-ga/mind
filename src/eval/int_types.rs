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

use std::collections::{HashMap, HashSet};

use crate::ast::{FnDefData, Module, Node, Span, TypeAnn};
use crate::eval::operand_order::is_operand;

mod decls;
mod evaluator;
mod generics;
mod lowering;
mod ops;
mod patterns;
mod shown;
mod ty;

pub(super) use decls::{Declared, Decls, Schemas};
pub(super) use evaluator::install_fns;
pub(super) use lowering::table as lowering_table;
use ty::{Int, Ty, arith, element, generic, int_of, merge, payload};

/// The engine that runs the module: each one reads the type of other operand shapes itself.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    Lowering,
    Evaluator,
}

/// A name in scope.
#[derive(Clone)]
struct Bound {
    ty: Ty,
    /// The engine records the type under the name.
    seen: bool,
    /// A 32-bit value of the back end (`Typer::is_half`).
    half: bool,
    /// The `let` with an untyped literal: an assignment may still give the type.
    open: Option<Span>,
}

pub(super) struct Typer<'d> {
    decls: &'d dyn Decls,
    engine: Engine,
    names: HashMap<String, Vec<Bound>>,
    order: Vec<String>,
    /// Literal bindings that some assignment gives a `u64`.
    unsigned: HashSet<Span>,
    found: HashSet<Span>,
    /// An 8- or 16-bit type occurs.
    narrow: bool,
    changed: bool,
}

/// The module with every lost integer type written out, and whether an 8- or 16-bit type
/// occurs in it. `None` when the engine reads every type of the module as it is.
fn elaborate(module: &Module, decls: &dyn Decls, engine: Engine) -> (Option<Module>, bool) {
    let mut typer = Typer::new(decls, engine);
    let mut typed: Vec<(usize, Node)> = Vec::new();
    // Module-level bindings first: a function above them reads them too.
    for functions in [false, true] {
        for (at, item) in module.items.iter().enumerate() {
            if functions == matches!(item, Node::FnDef(..) | Node::Block { .. }) {
                typed.extend(typer.item(item).map(|item| (at, item)));
            }
        }
    }
    if typed.is_empty() {
        return (None, typer.narrow);
    }
    let mut out = module.clone();
    for (at, item) in typed {
        out.items[at] = item;
    }
    (Some(out), typer.narrow)
}

/// [`elaborate`] for one function, the instance of a generic template.
pub(super) fn elaborate_instance(item: Node, decls: &dyn Decls) -> Node {
    let typed = Typer::new(decls, Engine::Lowering).item(&item);
    typed.unwrap_or(item)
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
            narrow: false,
            changed: false,
        }
    }

    /// The typed copy of a module-level item, when a type in it was lost.
    fn item(&mut self, item: &Node) -> Option<Node> {
        let before = std::mem::replace(&mut self.changed, false);
        let mut typed = item.clone();
        let name = match item {
            Node::FnDef(fd, _) => Some(&fd.name),
            Node::Const { name, .. } => Some(name),
            _ => None,
        };
        let _scope = name.and_then(|name| self.decls.enter(name));
        match &mut typed {
            Node::FnDef(fd, _) => self.function(fd),
            Node::Block { stmts, .. } => {
                for stmt in stmts {
                    if let Some(typed) = self.item(stmt) {
                        *stmt = typed;
                    }
                }
            }
            other => {
                self.expr(other);
            }
        }
        let changed = std::mem::replace(&mut self.changed, before);
        self.changed |= changed;
        changed.then_some(typed)
    }

    fn function(&mut self, fd: &mut FnDefData) {
        // An assignment may show that a literal binding is a `u64`: then type the body again.
        self.unsigned.clear();
        loop {
            let mut body = fd.body.clone();
            let mark = self.order.len();
            for param in &fd.params {
                let ty = Ty::Is(self.decls.resolve(&param.ty));
                let half = matches!(ty.int(), Some(Int::Half(_)));
                self.bind(&param.name, ty, true);
                self.mark(&param.name, |bound| bound.half = half);
            }
            self.stmts(&mut body);
            self.close(mark);
            if self.found.is_subset(&self.unsigned) {
                self.found.clear();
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
            open: None,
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

    /// The type of the value of a statement list.
    fn stmts(&mut self, stmts: &mut [Node]) -> Ty {
        let mark = self.order.len();
        let mut last = Ty::No;
        let mut diverges = false;
        for stmt in stmts {
            last = self.expr(stmt);
            diverges |= last == Ty::Never;
        }
        self.close(mark);
        if diverges { Ty::Never } else { last }
    }

    /// Type `node`, and write each type that the engine does not read below it.
    fn expr(&mut self, node: &mut Node) -> Ty {
        let ty = match node {
            Node::Let { .. } => self.let_stmt(node),
            Node::Binary { .. } => self.binary(node),
            Node::Bitwise { .. } => self.bitwise(node),
            Node::Call { .. } => self.call(node),
            Node::MethodCall { .. } => self.method(node),
            Node::Match { .. } => self.match_expr(node),
            Node::Neg { .. } | Node::BitNot { .. } => self.unary(node),
            _ => self.other(node),
        };
        self.note(&ty);
        ty
    }

    fn other(&mut self, node: &mut Node) -> Ty {
        match node {
            Node::Lit(literal, span) => self.literal(literal, *span),
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.expr(inner),
            Node::As { expr, ty, .. } => {
                let from = self.expr(expr);
                let to = self.decls.resolve(ty);
                // The evaluator reads no alias.
                if self.engine == Engine::Evaluator && *ty != to {
                    *ty = to.clone();
                    self.changed = true;
                }
                if from.int() == Some(Int::U64) && ty::is_float(&to) {
                    self.show_unsigned(expr);
                }
                Ty::Is(to)
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.stmts(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.expr(cond);
                let then = self.stmts(then_branch);
                match else_branch {
                    Some(branch) => merge(then, self.stmts(branch)),
                    None => Ty::No,
                }
            }
            Node::While { cond, body, .. } => {
                self.expr(cond);
                self.stmts(body);
                Ty::No
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                let ty = arith(self.expr(start), self.expr(end)).or_i64();
                if self.engine == Engine::Evaluator && ty.int() == Some(Int::U64) {
                    self.show_unsigned(start);
                }
                self.loop_body(var, ty, body)
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let ty = element(self.expr(collection));
                self.loop_body(var, ty, body)
            }
            Node::Closure(data, _) => {
                let mark = self.order.len();
                for param in &data.params {
                    let ty = Ty::Is(self.decls.resolve(&param.ty));
                    self.bind(&param.name, ty, true);
                }
                self.stmts(&mut data.body);
                self.close(mark);
                Ty::No
            }
            Node::LetTuple { names, value, .. } => {
                let parts = match self.expr(value) {
                    Ty::Is(TypeAnn::Tuple { elements }) => elements,
                    _ => Vec::new(),
                };
                for (i, name) in names.iter().enumerate() {
                    let ty = parts.get(i).map_or(Ty::No, Ty::of);
                    self.bind(name, ty, false);
                }
                Ty::No
            }
            Node::Assign { name, value, .. } => {
                let ty = self.expr(value);
                let Some(target) = self.bound(name).cloned() else {
                    return Ty::No;
                };
                match (target.ty.int(), ty.int(), &target.ty) {
                    (_, Some(Int::U64), _) if target.open.is_some() => {
                        self.found.extend(target.open);
                    }
                    // The evaluator keeps no width with a name.
                    (Some(Int::Narrow(_) | Int::Half(_)), _, Ty::Is(ann))
                        if self.engine == Engine::Evaluator && target.ty != ty =>
                    {
                        self.cast(value, ann);
                    }
                    (Some(Int::Wide), Some(Int::U64), Ty::Is(ann)) => self.cast(value, ann),
                    _ => {}
                }
                Ty::No
            }
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.expr(value);
                }
                Ty::Never
            }
            Node::Break { .. } | Node::Continue { .. } => Ty::Never,
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let owner = self.expr(receiver);
                let ty = self.field(&owner, field);
                if let (Engine::Lowering, Ty::Is(tuple @ TypeAnn::Tuple { .. })) =
                    (self.engine, owner.or_i64())
                    && ty != Ty::No
                {
                    self.cast(receiver, &tuple);
                }
                ty
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let of = self.expr(receiver);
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
            Node::Try { inner, .. } => payload(&self.expr(inner), 0),
            Node::StructLit { name, fields, .. } => {
                for field in fields {
                    self.expr(&mut field.value);
                }
                Ty::Is(self.decls.resolve(&TypeAnn::Named(name.clone())))
            }
            Node::Tuple { elements, .. } => {
                let parts = elements.iter_mut().map(|e| self.expr(e).ann());
                Ty::Is(TypeAnn::Tuple {
                    elements: parts.collect(),
                })
            }
            Node::ArrayLit { elements, .. } => {
                let types: Vec<Ty> = elements.iter_mut().map(|e| self.expr(e)).collect();
                match types.into_iter().reduce(merge) {
                    Some(ty) => generic("array", vec![ty.ann()]),
                    None => Ty::No,
                }
            }
            _ => {
                for child in super::closures::node_children_mut(node) {
                    self.expr(child);
                }
                Ty::No
            }
        }
    }
}
