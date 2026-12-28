// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Arithmetic on constants whose number is outside its type.
//!
//! `N + 100` of a `const N: u8 = 200` is 44, the part of 300 that a `u8` holds. The type check
//! names both numbers. The same for a whole number that a float place does not hold exactly:
//! 9007199254740993 is 9007199254740992 as an `f64`. Only a module that reads a narrow constant in
//! such an expression, or writes such a number, is typed for it, and the lowering notes nothing.

use std::collections::{BTreeMap, HashSet};

use super::ty::above_i64;
use super::{Int, Typer, lowering, mixed};
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use crate::eval::declared_width::{NarrowScalar, apply_narrow_kind};
use crate::opt::fold::const_int;
use crate::type_checker::nerve_walk::any;

/// The name that `value` only repeats.
pub(super) fn named(value: &Node) -> Option<&str> {
    match value {
        Node::Paren(inner, _) => named(inner),
        Node::Lit(Literal::Ident(name), _) => Some(name),
        _ => None,
    }
}

/// The number of an expression, the value that is left of it, and its type.
pub(crate) struct CutNumber {
    pub(crate) number: i128,
    pub(crate) value: i128,
    pub(crate) ty: String,
}

/// The numbers of the constants that a written type may cut: the own ones, `None` for each other
/// own constant, and those of each other module.
#[derive(Default)]
pub(super) struct Constants {
    own: BTreeMap<String, Option<i64>>,
    others: BTreeMap<String, Vec<(String, i64)>>,
}

/// The constants of the project with a written type, each with its module.
#[cfg(feature = "cross-module-imports")]
fn others() -> BTreeMap<String, Vec<(String, i64)>> {
    use crate::ir::project_consts::project_const_value;
    let mut found: BTreeMap<String, Vec<(String, i64)>> = BTreeMap::new();
    crate::qualified_enums::each_const_type(&mut |key, ty| {
        let Some((owner, name)) = key.rsplit_once('.').filter(|_| narrow(ty)) else {
            return;
        };
        if let Some(number) = project_const_value(key).as_ref().and_then(const_int) {
            let found = found.entry(name.to_string()).or_default();
            found.push((owner.to_string(), number));
        }
    });
    found
}

#[cfg(not(feature = "cross-module-imports"))]
fn others() -> BTreeMap<String, Vec<(String, i64)>> {
    BTreeMap::new()
}

/// The module that `lib.K` names at `span`; the outer `None` for a name without its module.
#[cfg(feature = "cross-module-imports")]
fn written_owner(span: Span, name: &str) -> Option<Option<String>> {
    crate::project::active_module_table::owned_consts::written_owner(span, name)
}

#[cfg(not(feature = "cross-module-imports"))]
fn written_owner(_span: Span, _name: &str) -> Option<Option<String>> {
    None
}

/// May a constant of the written type `ty` have fewer than 64 bits? An alias may.
fn narrow(ty: &TypeAnn) -> bool {
    !matches!(ty, TypeAnn::ScalarI64 | TypeAnn::ScalarF64)
}

impl Constants {
    fn of(module: &Module) -> Self {
        let mut all = Vec::new();
        lowering::constants(&module.items, &mut all);
        let own = all.iter().map(|(name, ty, value)| {
            let number = ty.as_ref().filter(|ty| narrow(ty)).and(const_int(value));
            ((*name).clone(), number)
        });
        let mut found = Self {
            own: own.collect(),
            others: others(),
        };
        // `const M = N;` has the type and the number of `N`; a chain is no longer than the list.
        let names = |(name, ty, value): &lowering::Const| match ty {
            None => Some((name.to_string(), named(value)?.to_string(), value.span())),
            Some(_) => None,
        };
        let repeated: Vec<_> = all.iter().filter_map(names).collect();
        for _ in 0..repeated.len() {
            for (name, of, span) in &repeated {
                let number = found.number(of, *span);
                found.own.insert(name.clone(), number);
            }
        }
        found
    }

    fn has(&self, name: &str) -> bool {
        match self.own.get(name) {
            Some(number) => number.is_some(),
            None => self.others.contains_key(name),
        }
    }

    fn number(&self, name: &str, span: Span) -> Option<i64> {
        let others = self.others.get(name).map_or(&[][..], Vec::as_slice);
        if let Some(owner) = written_owner(span, name) {
            let owner = owner?;
            return Some(others.iter().find(|(of, _)| *of == owner)?.1);
        }
        // An own constant hides the one of its name in another module, also without a number here.
        self.own.get(name).copied().unwrap_or(match others {
            [(_, number)] => Some(*number),
            _ => None,
        })
    }
}

impl Typer<'_> {
    /// Keep the place of the operation `node` of the type `int` when that type cuts its number.
    pub(super) fn note_cut(&mut self, node: &Node, int: Int) {
        let (Some(constants), Int::Narrow(kind) | Int::Half(kind)) = (&self.mixed.constants, int)
        else {
            return;
        };
        let Some(number) = self.exact(constants, node) else {
            return;
        };
        let value = apply_narrow_kind(number, kind);
        if value != number {
            let ty = match kind {
                NarrowScalar::Signed(width) => format!("i{width}"),
                NarrowScalar::Unsigned(width) => format!("u{width}"),
            };
            let at = (node.span().start(), node.span().end());
            let (number, value) = (number.into(), value.into());
            self.mixed.cut.insert(at, CutNumber { number, value, ty });
        }
    }

    /// Keep the place of each whole number in `value` that a float place, an `f32` when `single`,
    /// holds as another number.
    pub(super) fn note_inexact(&mut self, value: &mut Node, single: bool) {
        if self.mixed.constants.is_none() {
            return;
        }
        let above = above_i64(value);
        match value {
            Node::Lit(Literal::Int(n), span) => {
                let number: i128 = if above {
                    (*n as u64).into()
                } else {
                    (*n).into()
                };
                let held = number as f64;
                let held = if single { f64::from(held as f32) } else { held };
                if held as i128 != number {
                    let cut = CutNumber {
                        number,
                        value: held as i128,
                        ty: if single { "f32" } else { "f64" }.to_string(),
                    };
                    self.mixed.cut.insert((span.start(), span.end()), cut);
                }
            }
            Node::Lit(..) => {}
            Node::Neg { operand, .. } => self.note_inexact(operand, single),
            _ => {
                let ends = Self::ends(value).into_iter();
                ends.for_each(|end| self.note_inexact(end, single));
            }
        }
    }

    fn exact(&self, constants: &Constants, node: &Node) -> Option<i64> {
        match node {
            Node::Lit(Literal::Int(number), _) => Some(*number),
            Node::Lit(Literal::Ident(name), span) if self.bound(name).is_none() => {
                constants.number(name, *span)
            }
            Node::Paren(inner, _) => self.exact(constants, inner),
            Node::Neg { operand, .. } => self.exact(constants, operand)?.checked_neg(),
            Node::Binary {
                op, left, right, ..
            } => {
                let left = self.exact(constants, left)?;
                let right = self.exact(constants, right)?;
                match op {
                    BinOp::Add => left.checked_add(right),
                    BinOp::Sub => left.checked_sub(right),
                    BinOp::Mul => left.checked_mul(right),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// Can a float place hold another number than the one that `node` writes? An `f32` holds each
/// whole number up to 2^24.
fn is_large(node: &Node) -> bool {
    matches!(node, Node::Lit(Literal::Int(n), _) if n.unsigned_abs() > 1 << 24)
}

/// Each `+`, `-` and `*` of `module` with a narrow constant whose number is outside its type, and
/// each whole number that its float place does not hold.
pub(crate) fn cut_numbers(module: &Module) -> Vec<(Span, CutNumber)> {
    let sums = |node: &Node| {
        matches!(
            node,
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                ..
            }
        )
    };
    let first = |node: &Node| sums(node) || is_large(node);
    if !module.items.iter().any(|item| any(item, &first)) {
        return Vec::new();
    }
    let constants = Constants::of(module);
    let reads =
        |node: &Node| matches!(node, Node::Lit(Literal::Ident(name), _) if constants.has(name));
    let asks = |node: &Node| is_large(node) || (sums(node) && any(node, &reads));
    let asked: HashSet<usize> = (0..module.items.len())
        .filter(|&at| any(&module.items[at], &asks))
        .collect();
    if asked.is_empty() {
        return Vec::new();
    }
    let state = mixed::State::reading(constants);
    let places = mixed::noted(module, &|at| asked.contains(&at), state).cut;
    let places = places.into_iter();
    places
        .map(|((start, end), cut)| (Span::new(start, end), cut))
        .collect()
}
