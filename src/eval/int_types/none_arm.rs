// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `None` arm above the last one is the variant `None` of an `Option`, never a binding.
//!
//! The parser gives every bare name of a pattern as a binding, and only the type of the scrutinee
//! tells what `None` is, so the pass that has the type writes the variant. The last arm stays: the
//! arms above it leave only `None` to it.
//!
//! In the check an arm without a guard changes only when the arms take every value and none of
//! them is dead. Any other match, and one on a value that is not known to be an `Option`, keeps
//! its refusal (E2301).

use std::collections::HashMap;

use super::ty::{Ty, generic, payload};
use super::{Engine, Typer, elaborate, lowering_table};
use crate::ast::{Literal, MatchArm, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::{callees, type_aliases::LocalTypeAliases};
use crate::type_checker::nerve_walk;

#[derive(Default)]
pub(super) struct State {
    /// Each `Option` in the record of a closure, which declares every field as an `i64`.
    options: HashMap<(String, String), Ty>,
    /// The check runs the pass: an incomplete match keeps its `None` arm.
    strict: bool,
}

/// The `None` of a guarded arm when a later arm reads `None` (`operand_order::match_names`): the
/// guard and the body then start with a `let` of the written name.
const APART: &str = "__mind_arm_None";

fn is_none(arm: &MatchArm) -> bool {
    matches!(&arm.pattern, Pattern::Ident(name) if name == "None" || name == APART)
}

fn is_apart(stmt: &Node) -> bool {
    let from = |value: &Node| matches!(value, Node::Lit(Literal::Ident(name), _) if name == APART);
    matches!(stmt, Node::Let { value, .. } if from(value))
}

/// Does the arm take every `Some`? The lowering reads each name in the list as a binding.
fn takes_each_some(arm: &MatchArm) -> bool {
    let whole = |args: &[Pattern]| matches!(args, [Pattern::Ident(_) | Pattern::Wildcard]);
    arm.guard.is_none()
        && matches!(&arm.pattern, Pattern::EnumVariant { path, args } if path == "Some" && whole(args))
}

fn is_option(ty: &Ty) -> bool {
    matches!(ty, Ty::Is(TypeAnn::Generic { name, .. }) if name == "Option")
}

/// The module as the check of its match arms reads it, when a `None` arm stands above the last
/// arm of a match.
pub(crate) fn with_none_variants(module: &Module) -> Option<Module> {
    let above_last = |node: &Node| match node {
        Node::Match { arms, .. } => arms.iter().rev().skip(1).any(is_none),
        _ => false,
    };
    let mut items = module.items.iter();
    if !items.any(|item| nerve_walk::any(item, &above_last)) {
        return None;
    }
    let aliases = LocalTypeAliases::new(&module.items);
    let _active = aliases.install();
    callees::install(module, &aliases);
    let table = lowering_table(module);
    let mut typer = Typer::new(&table, Engine::Lowering);
    typer.none.strict = true;
    elaborate(module, typer).0
}

impl Typer<'_> {
    /// The type of `value`: `of`, or an `Option` that the pass has no type for. A bare `None` does
    /// not tell its payload, and the record of a closure declares every field as an `i64`.
    pub(super) fn or_option(&self, value: &Node, of: Ty) -> Ty {
        let option = match value {
            Node::Paren(inner, _) => return self.or_option(inner, of),
            Node::Lit(Literal::Ident(name), _) => match self.bound(name) {
                Some(bound) => bound.option.clone(),
                None if matches!(name.as_str(), "None" | "Option::None") => {
                    Some(generic("Option", vec![Ty::No.ann()]))
                }
                None => None,
            },
            Node::FieldAccess {
                receiver, field, ..
            } => match &**receiver {
                Node::Lit(Literal::Ident(record), _) => {
                    let record = self.bound(record).and_then(|bound| bound.ty.name());
                    let key = record.map(|record| (record.to_string(), field.clone()));
                    key.and_then(|key| self.none.options.get(&key).cloned())
                }
                _ => None,
            },
            _ => None,
        };
        option.unwrap_or(of)
    }

    /// Keep each such `Option` under the name that a `let` or a closure gives it.
    pub(super) fn keep_options(&mut self, node: &Node) {
        match node {
            Node::Let {
                name,
                ann: None,
                value,
                ..
            } => {
                let of = self.or_option(value, Ty::No);
                if is_option(&of) {
                    self.mark(name, |bound| bound.option = Some(of));
                }
            }
            // The function of a closure is typed after the record.
            Node::StructLit { name, fields, .. } if name.starts_with("__clenv_") => {
                for field in fields {
                    let Node::Lit(Literal::Ident(value), _) = &field.value else {
                        continue;
                    };
                    let of = self.bound(value).map_or(Ty::No, |bound| bound.ty.clone());
                    let of = self.or_option(&field.value, of);
                    if is_option(&of) {
                        let key = (name.clone(), field.name.clone());
                        self.none.options.insert(key, of);
                    }
                }
            }
            _ => {}
        }
    }

    /// Write the variant into the `None` arms of a match on a value of type `of`.
    pub(super) fn none_arms(&mut self, of: &Ty, arms: &mut [MatchArm]) {
        if let Ty::Is(TypeAnn::Ref { target, .. }) = of {
            return self.none_arms(&Ty::of(target), arms);
        }
        if !is_option(of) || self.engine == Engine::Updates {
            return;
        }
        let complete = !self.none.strict || self.is_complete(of, arms);
        // Behind such an arm a guarded one runs for `None` only: its code stays as it is.
        let some = arms.iter().position(takes_each_some).unwrap_or(arms.len());
        let above = arms.len().saturating_sub(1);
        for (at, arm) in arms[..above].iter_mut().enumerate() {
            if !is_none(arm) || (arm.guard.is_some() && some < at) {
                continue;
            }
            if arm.guard.is_none() && !complete {
                continue;
            }
            for code in arm.guard.iter_mut().chain([&mut arm.body]) {
                if let Node::Block { stmts, .. } = code {
                    stmts.retain(|stmt| !is_apart(stmt));
                }
            }
            // The evaluator compares the spelling of the value.
            let path = match self.engine {
                Engine::Lowering | Engine::Updates => "Option::None",
                Engine::Evaluator => "None",
            };
            arm.pattern = Pattern::EnumVariant {
                path: path.to_string(),
                args: Vec::new(),
            };
            self.changed = true;
        }
    }

    /// Do `arms` take every value of the `Option` type `of`, one `None` arm without a guard
    /// above the last arm among them, with no arm that is dead or does not fit?
    fn is_complete(&self, of: &Ty, arms: &[MatchArm]) -> bool {
        let held = payload(of, 0).or_i64();
        let open = |arm: &MatchArm| arm.guard.is_none();
        let Some((last, above)) = arms.split_last() else {
            return false;
        };
        let Some(none) = above.iter().position(|arm| open(arm) && is_none(arm)) else {
            return false;
        };
        let fits = |(at, arm): (usize, &MatchArm)| match is_none(arm) {
            true => at <= none,
            false => !open(arm) && self.takes_some(&arm.pattern, &held),
        };
        open(last) && self.takes_some(&last.pattern, &held) && above.iter().enumerate().all(fits)
    }

    /// Does `pattern` take every `Some` whose payload is of type `held`?
    fn takes_some(&self, pattern: &Pattern, held: &Ty) -> bool {
        match pattern {
            Pattern::EnumVariant { path, args } => {
                path == "Some" && matches!(&args[..], [part] if self.takes_all(part, held))
            }
            Pattern::Tuple(_) => false,
            other => self.takes_all(other, held),
        }
    }

    fn takes_all(&self, pattern: &Pattern, of: &Ty) -> bool {
        match (pattern, of) {
            (Pattern::Wildcard, _) => true,
            (Pattern::Ident(name), _) => self.binds(name),
            (Pattern::Tuple(parts), Ty::Is(TypeAnn::Tuple { elements })) => {
                let mut pairs = parts.iter().zip(elements);
                parts.len() == elements.len() && pairs.all(|(p, ty)| self.takes_all(p, &Ty::of(ty)))
            }
            _ => false,
        }
    }

    /// Is `name` in a pattern a binding, not the name of a variant or of a constant?
    fn binds(&self, name: &str) -> bool {
        !name.contains('.')
            && !matches!(name, "Some" | "None" | "Ok" | "Err")
            && !self.decls.schemas().names_variant(name)
            && !self.decls.is_constant(name)
            && self.decls.constant(name, Span::new(0, 0)).is_none()
    }
}
