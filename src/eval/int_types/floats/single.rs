// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that goes into an `f32` is rounded one time, from the text to the nearest `f32`.
//!
//! The parser keeps an `f64`, and an engine rounds that again: a text just above the middle of
//! two `f32` became the middle first, and then the even neighbor. The parser notes each literal
//! where the two ways differ (`SourceSpelling::single_floats`), and this pass writes the `f32`
//! itself at each place of that type.

use std::collections::HashMap;

use super::super::Typer;
use super::super::ty::above_i64;
use super::is_f32;
use crate::ast::{Literal, Module, Node, TypeAnn};

/// The literals that an `f64` rounds to another `f32`, by the place and the bits of the `f64`.
pub(in crate::eval::int_types) type Rounded = HashMap<(usize, usize, u64), f32>;

pub(in crate::eval::int_types) fn of(module: &Module) -> Rounded {
    let all = module.spelling.single_floats.iter();
    all.map(|(at, double, single)| ((at.start(), at.end(), double.to_bits()), *single))
        .collect()
}

impl Typer<'_> {
    /// `value` is cast to the float type `to`.
    pub(in crate::eval::int_types) fn float_cast(&mut self, value: &mut Node, to: &TypeAnn) {
        self.ask_sign(value, None);
        if is_f32(to) {
            self.round_once(value);
        }
    }

    /// `value` is the default of `unwrap_or` beside a payload of the type `place`. A build writes
    /// it as an arm, and the place of the `match` rounds it; the test run calls the method.
    pub(in crate::eval::int_types) fn default_part(&mut self, value: &mut Node, place: &TypeAnn) {
        self.settle(value, place);
        if is_f32(place) {
            self.round_once(value);
        }
    }

    /// Write each number that gives `value` its value as the nearest `f32`, where rounding its
    /// `f64` gives another one.
    pub(in crate::eval::int_types) fn round_once(&mut self, value: &mut Node) {
        let above = above_i64(value);
        match value {
            Node::Lit(literal, span) => {
                let single = match literal {
                    Literal::Float(double) => {
                        let at = (span.start(), span.end(), double.to_bits());
                        self.float.rounded.get(&at).copied()
                    }
                    Literal::Int(n) => {
                        let (once, twice) = match above {
                            true => (*n as u64 as f32, *n as u64 as f64 as f32),
                            false => (*n as f32, *n as f64 as f32),
                        };
                        (once != twice).then_some(once)
                    }
                    _ => None,
                };
                if let Some(single) = single {
                    *literal = Literal::Float(f64::from(single));
                    self.changed = true;
                }
            }
            Node::Neg { operand, .. } => self.round_once(operand),
            Node::ArrayLit { elements, .. } => {
                elements.iter_mut().for_each(|part| self.round_once(part));
            }
            _ => {
                let ends = Self::ends(value).into_iter();
                ends.for_each(|end| self.round_once(end));
            }
        }
    }
}
