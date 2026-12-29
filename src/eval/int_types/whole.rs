// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A decimal number above the largest `i64` that stands alone is the number that it writes.
//!
//! The parser keeps the 64 bits of such a literal, as of one in base 16, 8 or 2, and both have the
//! type of their place. A constant without a written type is the same: beside an `i64` it has the
//! bits of an `i64`. Alone, under `print` or as the value of a new name, a number in base 16, 8 or
//! 2 stays these bits, and a decimal one is a `u64`: no `i64` holds what the text says.

use std::collections::{BTreeSet, HashSet};

use super::Typer;
use super::lowering::constants;
use crate::ast::{Literal, Module, Node};
use crate::eval::module_bindings::const_lookup_keys;

#[derive(Default)]
pub(super) struct Whole {
    /// The decimal literals above the largest `i64`, by their end and their word.
    literals: HashSet<(usize, i64)>,
    /// The constants without a written type that are such a literal.
    constants: BTreeSet<String>,
}

pub(super) fn of(module: &Module) -> Whole {
    let numbers = &module.spelling.whole_numbers;
    if numbers.is_empty() {
        return Whole::default();
    }
    let mut whole = Whole {
        literals: numbers.iter().copied().collect(),
        constants: BTreeSet::new(),
    };
    let mut all = Vec::new();
    constants(&module.items, &mut all);
    let named = all
        .into_iter()
        .filter(|(_, ty, value)| ty.is_none() && whole.writes(value));
    whole.constants = named.map(|(name, ..)| name.clone()).collect();
    whole
}

impl Whole {
    fn writes(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.writes(inner),
            Node::Lit(Literal::Int(word), span) => self.literals.contains(&(span.end(), *word)),
            _ => false,
        }
    }
}

impl Typer<'_> {
    /// Is `node` the name of a constant of this module that is a decimal number above an `i64`?
    pub(super) fn whole_constant(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.whole_constant(inner),
            Node::Lit(Literal::Ident(name), span) => {
                !self.whole.constants.is_empty()
                    && self.bound(name).is_none()
                    && !self.decls.qualified(*span)
                    && const_lookup_keys(name)
                        .0
                        .iter()
                        .any(|key| self.whole.constants.contains(key))
            }
            _ => false,
        }
    }

    /// Is `node` a decimal number above an `i64`, written here or as such a constant?
    pub(super) fn is_whole(&self, node: &Node) -> bool {
        self.whole.writes(node) || self.whole_constant(node)
    }
}
