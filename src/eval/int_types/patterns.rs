// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a name, a literal, a field, a loop variable, an `if` and a part of a pattern.

use super::calls::CLOSURE;
use super::float_payload::Sides;
use super::mixed::first_sign::Ask;
use super::rebind::Read;
use super::ty::{Int, Ty, arith, generic, merge, parts_of_ref, payload, through_ref};
use super::variants::{self, Binding};
use super::vec_element::grown_value;
use super::{Engine, Numbers, Typer, none_arm};
use crate::ast::{ClosureData, Literal, Node, Pattern, Span, TypeAnn};
use crate::eval::one_tuple;
use crate::eval::sum_methods::prelude_variant;
use crate::opt::comptime::eval_const_i64;

/// Whether a range starts at a written number so low that no run brings it above the largest `i64`.
pub(crate) fn starts_low(start: &Node) -> bool {
    eval_const_i64(start).is_some_and(|at| (0..=i64::MAX / 2).contains(&at))
}

/// The type of the counter of a loop over a range of the type `ty`: an `i64`, as each number that
/// the program gives no type. It holds each value of the range, but for a range that starts at a
/// `u64` which is no low written number: that one can go above the largest `i64`.
pub(super) fn counter(start: &Node, ty: Ty) -> Ty {
    match ty.int() {
        Some(Int::U64) if !starts_low(start) => ty,
        Some(_) => Ty::Is(TypeAnn::ScalarI64),
        None => ty,
    }
}

impl Typer<'_> {
    pub(super) fn literal(&self, literal: &Literal, span: Span) -> Ty {
        match literal {
            Literal::Int(_) => Ty::Lit,
            Literal::Float(_) => Ty::Is(TypeAnn::ScalarF64),
            Literal::Str(_) => Ty::Is(TypeAnn::Named("String".to_string())),
            Literal::Ident(name) => match self.bound(name) {
                // `lib.K` is the constant of `lib`, whatever `K` is here.
                Some(bound) if !self.decls.qualified(span) => bound.ty.clone(),
                _ => match self.decls.constant(name, span) {
                    Some(ty) => Ty::Is(ty),
                    None => match self.variant_of(name) {
                        Ty::No => self.declared_variant(name),
                        ty => ty,
                    },
                },
            },
        }
    }

    /// The numbers of the variants of the enum `ty`; empty when they are the tags.
    pub(super) fn numbers(&self, ty: &Ty) -> Numbers {
        let name = ty.name().filter(|_| self.numbered);
        name.map_or_else(Numbers::new, |name| self.decls.numbers(name))
    }

    /// The type of the variant `path` of an enum that has such numbers.
    pub(super) fn variant_of(&self, path: &str) -> Ty {
        let owner = || match path.rsplit_once("::") {
            Some((owner, _)) => Some(owner.to_string()),
            None => self.decls.enum_of(path),
        };
        let owner = self.numbered.then(owner).flatten();
        let ty = owner.map_or(Ty::No, |owner| Ty::Is(TypeAnn::Named(owner)));
        match self.numbers(&ty).is_empty() {
            true => Ty::No,
            false => ty,
        }
    }

    /// The value is a closure of the result that is written.
    pub(super) fn closure(&mut self, data: &mut ClosureData, span: Span) -> Ty {
        self.note_captures(span, &data.captures);
        let mark = self.order.len();
        let ret = data.ret_type.as_ref().map(|ty| self.decls.resolve(ty));
        let result = std::mem::replace(&mut self.variants.result, ret.clone());
        let outer = self.result.take();
        for param in &data.params {
            let ty = Ty::Is(self.decls.resolve(&param.ty));
            self.bind(&param.name, ty, true);
        }
        self.stmts(&mut data.body, Read::Value, ret.as_ref());
        self.close(mark);
        (self.result, self.variants.result) = (outer, result);
        ret.map_or(Ty::No, |ret| generic(CLOSURE, vec![ret]))
    }

    /// The type of the bounds of a `for` loop, whose comparison reads the sign of `start`.
    pub(super) fn bounds(&mut self, start: &mut Node, end: &mut Node) -> Ty {
        self.ask_sign(start, Some(Ask::Shown));
        self.ask_sign(end, Some(Ask::Shown));
        let ty = match self.engine {
            // The loop may read its range again for each turn: an update in it stays as it is.
            Engine::Updates => {
                let changed = self.changed;
                let ty = arith(self.expr(&mut start.clone()), self.expr(&mut end.clone()));
                self.changed = changed;
                ty
            }
            _ => {
                let (from, to) = (self.expr(start), self.expr(end));
                // A bound behind a borrow is that integer.
                let (from, to) = (through_ref(from), through_ref(to));
                if let Some(ty) = self.mixed_range(start, &from, end, &to) {
                    return ty;
                }
                arith(from, to)
            }
        };
        // The word of a literal above `i64::MAX` is negative: no `i64` holds the number.
        let high = |node: &Node| matches!(node, Node::Lit(Literal::Int(n), _) if *n < 0);
        let high = ty == Ty::Lit && (high(start) || high(end));
        let ty = if high {
            Ty::Is(TypeAnn::Named("u64".to_string()))
        } else {
            ty.or_i64()
        };
        // A field or a constant of the lowering has no mark: `show_unsigned` writes it.
        // The counter from a low start is an `i64` (`counter`), so the end gets it there.
        if high || ty.int() == Some(Int::U64) {
            let low = !high && starts_low(start);
            self.show_unsigned(if low { end } else { start });
        }
        ty
    }

    pub(super) fn loop_body(
        &mut self,
        var: &str,
        ty: Ty,
        body: &mut [Node],
        from: Option<Binding>,
    ) -> Ty {
        let mark = self.order.len();
        self.bind(var, ty, false);
        self.mark(var, |bound| bound.from = from);
        self.stmts(body, Read::Nobody, None);
        self.close(mark);
        Ty::No
    }

    pub(super) fn field(&self, owner: &Ty, field: &str) -> Ty {
        if let (Ty::Is(TypeAnn::Tuple { elements }), Ok(at)) = (owner, field.parse::<usize>()) {
            return elements.get(at).map_or(Ty::No, Ty::of);
        }
        let captured = |name: &str| self.captured.get(&(name.to_string(), field.to_string()));
        if let Some(ty) = owner.name().and_then(captured) {
            return ty.clone();
        }
        let found = owner.name().and_then(|name| self.decls.field(name, field));
        match found {
            Some(ty) => Ty::Is(self.decls.resolve(&ty)),
            // The length of a collection or a string.
            None if matches!(field, "len" | "length") && *owner != Ty::No => {
                Ty::Is(TypeAnn::ScalarI64)
            }
            None => Ty::No,
        }
    }

    pub(super) fn if_expr(&mut self, node: &mut Node, kept: Read, want: Option<&TypeAnn>) -> Ty {
        let Node::If {
            cond,
            then_branch,
            else_branch,
            span,
        } = node
        else {
            return Ty::No;
        };
        self.whole(cond);
        let mut sides = Sides::default();
        self.float.branch += 1;
        let then = self.stmts(then_branch, kept, want);
        self.side(&mut sides, &then);
        let mut list = grown_value(&then);
        let value = match else_branch.as_mut() {
            Some(branch) => {
                let other = self.stmts(branch, kept, want);
                self.side(&mut sides, &other);
                list = list.or_else(|| grown_value(&other));
                let new = |stmts: &[Node]| stmts.last().is_some_and(|last| self.empty(last));
                match (new(then_branch), new(branch)) {
                    (true, false) => self.with_empty(other, Some(then)),
                    (false, true) => self.with_empty(then, Some(other)),
                    _ => {
                        self.join_sums(&then, &other, *span);
                        merge(then, other)
                    }
                }
            }
            None => Ty::No,
        };
        self.float.branch -= 1;
        let values = (then_branch.last_mut().into_iter())
            .chain(else_branch.as_mut().and_then(|branch| branch.last_mut()));
        let made = self.joined(sides, kept != Read::Nobody, *span, values);
        if let Some(branch) = else_branch {
            let ends = then_branch.last_mut().into_iter().chain(branch.last_mut());
            self.heap_ends(want, list, ends);
        }
        made.unwrap_or(value)
    }

    pub(super) fn match_expr(&mut self, node: &mut Node, kept: Read, want: Option<&TypeAnn>) -> Ty {
        let Node::Match {
            scrutinee,
            arms,
            span,
        } = node
        else {
            return Ty::No;
        };
        let mut matched = self.matched_type(arms.iter().map(|arm| &arm.pattern));
        if let Some(TypeAnn::Generic { args, .. }) = &mut matched {
            for (i, arg) in args.iter_mut().enumerate() {
                arg.clone_from(self.variants.of((*span, i)).unwrap_or(&variants::hole()));
            }
        }
        let of = parts_of_ref(self.at(scrutinee, matched.as_ref()));
        self.none_arms(&self.or_option(scrutinee, of.clone()), arms);
        self.own_patterns(arms, &of);
        self.match_sum(scrutinee, &of, arms);
        let sum = self.or_option(scrutinee, of.clone()).is_sum();
        let mut sides = Sides::default();
        let mut value = Ty::Never;
        let mut empty = None;
        let mut list = None;
        self.float.branch += 1;
        for arm in arms.iter_mut() {
            let mark = self.order.len();
            self.mixed.enter_arm(arm);
            self.pattern(&arm.pattern, of.clone());
            self.hide_constants(arm);
            self.ones |= one_tuple::has_one(&arm.pattern);
            // A later use of the payload types the value that is matched.
            if let Pattern::EnumVariant { path, args } = &arm.pattern {
                if let (Some((_, first)), [Pattern::Ident(name)]) =
                    (prelude_variant(path), args.as_slice())
                {
                    self.mark(name, |bound| {
                        bound.from = Some((*span, usize::from(!first)));
                        bound.payload = sum;
                    });
                }
            }
            if let Some(guard) = &mut arm.guard {
                self.expr(guard);
            }
            // The body of an arm is lowered as a branch, a block elsewhere as an expression.
            let ty = match &mut arm.body {
                Node::Block { stmts, .. } => self.stmts(stmts, kept, want),
                body => {
                    self.kept = kept;
                    self.at(body, want)
                }
            };
            self.side(&mut sides, &ty);
            list = list.or_else(|| grown_value(&ty));
            match self.empty(&arm.body) {
                true => empty = Some(ty),
                false => {
                    self.join_sums(&value, &ty, *span);
                    value = merge(value, ty);
                }
            }
            self.close(mark);
        }
        self.float.branch -= 1;
        let values = arms.iter_mut().map(|arm| &mut arm.body);
        let made = self.joined(sides, kept != Read::Nobody, *span, values);
        self.heap_ends(want, list, arms.iter_mut().map(|arm| &mut arm.body));
        made.unwrap_or_else(|| self.with_empty(value, empty))
    }

    /// Has the matched value the struct that its patterns name?
    pub(super) fn same_struct(&self, from: &Ty, declared: &TypeAnn) -> bool {
        let owner = self.decls.owner();
        let layout = |name: &str| self.decls.schemas().fields(name, owner.as_deref());
        let bare = |name: &str| name.rsplit('.').next().map(str::to_string);
        match (from, from.name(), Ty::Is(declared.clone()).name()) {
            (Ty::Never, ..) => true,
            (_, Some(have), Some(want)) => bare(have) == bare(want) && layout(have) == layout(want),
            _ => false,
        }
    }

    /// Type a value that an operator reads as a whole. The evaluator holds the parts of a tuple,
    /// so there the value of `(e,)` is its part; a compiled one is `e` already (`one_tuple`).
    pub(super) fn whole(&mut self, node: &mut Node) -> Ty {
        let ty = self.expr(node);
        self.whole_of(node, ty)
    }

    /// [`Self::whole`] of a typed `node`.
    pub(super) fn whole_of(&mut self, node: &mut Node, mut ty: Ty) -> Ty {
        while let (Engine::Evaluator, Ty::Is(TypeAnn::Tuple { elements })) = (self.engine, &ty) {
            let [element] = elements.as_slice() else {
                break;
            };
            let (element, span) = (Ty::of(element), node.span());
            let tuple = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
            *node = Node::FieldAccess {
                receiver: Box::new(tuple),
                field: "0".to_string(),
                span,
            };
            self.changed = true;
            ty = element;
        }
        ty
    }

    /// Bind the names of `pattern`, matched on a value of type `of`.
    pub(super) fn pattern(&mut self, pattern: &Pattern, of: Ty) {
        match pattern {
            Pattern::Ident(name) => {
                self.bind(name, none_arm::bound(name, of), false);
                self.mark(name, |bound| bound.constant = true);
            }
            Pattern::Tuple(parts) => {
                let types = match of {
                    Ty::Is(TypeAnn::Tuple { elements }) => elements,
                    _ => Vec::new(),
                };
                for (i, part) in parts.iter().enumerate() {
                    let ty = types.get(i).map_or(Ty::No, Ty::of);
                    self.pattern(part, ty);
                }
            }
            Pattern::EnumVariant { path, args } => {
                for (i, arg) in args.iter().enumerate() {
                    let ty = match path.rsplit("::").next() {
                        Some("Some" | "Ok") if of.is_sum() => payload(&of, 0),
                        Some("Err") if of.is_sum() => payload(&of, 1),
                        // A bare `Ok` of an own enum: the value says whose variant it is.
                        Some("Some" | "Ok" | "Err") if !path.contains("::") => match &of {
                            Ty::Is(TypeAnn::Named(owner)) => {
                                self.payload_of(&format!("{owner}::{path}"), |_, at| at == i)
                            }
                            _ => self.payload_of(path, |_, at| at == i),
                        },
                        _ => self.payload_of(path, |_, at| at == i),
                    };
                    self.pattern(arg, ty);
                }
            }
            Pattern::EnumStruct { path, fields } => {
                for (field, part) in fields {
                    let ty = self.payload_of(path, |name, _| name == Some(field.as_str()));
                    self.pattern(part, ty);
                }
            }
            Pattern::Literal(literal) => self.mixed.number_pattern(literal, &of),
            Pattern::Wildcard => {}
        }
    }

    pub(super) fn payload_of(&self, path: &str, pick: impl Fn(Option<&str>, usize) -> bool) -> Ty {
        let Some((types, names)) = self.decls.payload(path) else {
            return Ty::No;
        };
        let at = (0..types.len()).find(|i| pick(names.get(*i).map(String::as_str), *i));
        at.map_or(Ty::No, |i| Ty::Is(self.decls.resolve(&types[i])))
    }

    /// The type of the values that `patterns` match, by the enum that they name.
    pub(super) fn matched_type<'p>(
        &self,
        mut patterns: impl Iterator<Item = &'p Pattern>,
    ) -> Option<TypeAnn> {
        self.shared()?;
        patterns.find_map(|pattern| self.pattern_type(pattern))
    }

    fn pattern_type(&self, pattern: &Pattern) -> Option<TypeAnn> {
        match pattern {
            Pattern::Tuple(parts) => {
                variants::tuple_of(parts.iter().map(|part| self.pattern_type(part)))
            }
            Pattern::EnumVariant { path, .. } | Pattern::EnumStruct { path, .. } => {
                match prelude_variant(path) {
                    Some((family, _)) => Some(variants::sum(family)),
                    None if path.contains("::") => {
                        Some(TypeAnn::Named(variants::enum_of(path).to_string()))
                    }
                    None => {
                        let mut owners = self.shared()?.get(path.as_str())?.iter();
                        let owner = owners.next().filter(|_| owners.next().is_none())?;
                        Some(TypeAnn::Named(variants::enum_of(owner).to_string()))
                    }
                }
            }
            _ => None,
        }
    }
}
