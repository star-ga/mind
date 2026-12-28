// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Writes the `std.num` function into a number call; lowering and the evaluator run this pass.

use super::super::ty::{Int, Ty, is_float};
use super::super::{Declared, Engine, Typer};
use crate::ast::{Node, Span, TypeAnn};

const UNSIGNED: &str = "`abs`, `min`, `max`, `pow`, `gcd` and `clamp` take `i64` or `f64`, and \
                        an argument is a `u64`: write `x as i64`";
const SINGLE: &str = "`abs`, `min`, `max` and `clamp` take `i64` or `f64`, and an argument is \
                      an `f32`: write `x as f64`";

const MIXED: &str = "`abs`, `min`, `max` and `clamp` take all `i64` or all `f64`, and an \
                     integer stands beside a float: write `x as f64`";

const INTEGERS: &str = "`gcd` and `pow` take integers, and an argument is a float: write it \
                        `as i64`, or call `pow` of std.detmath for a float power";

fn single(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::ScalarF32) || matches!(ty, TypeAnn::Named(name) if name == "f32")
}

/// A word that gives an `f64`: the pass has no declaration of its result.
fn float_word(arg: &Node) -> bool {
    matches!(arg, Node::Call { callee, .. }
        if ["sqrt", "__mind_bits_to_f64", "__mind_conv_f64"].contains(&callee.as_str()))
}

impl Typer<'_> {
    /// The `std.num` function the call means, its name written into `callee`.
    pub(super) fn number_call(
        &mut self,
        callee: &mut String,
        args: &[Node],
        types: &[Ty],
        span: Span,
    ) -> Option<Declared> {
        let named = crate::number_fns::find(callee).filter(|_| self.engine != Engine::Updates)?;
        let number = |ty: &Ty| match ty {
            Ty::Is(ty) => is_float(ty) || Ty::Is(ty.clone()).int().is_some(),
            _ => true,
        };
        if !types.iter().all(number) {
            return None;
        }
        let typed = |ty: &Ty| matches!(ty, Ty::Is(ty) if is_float(ty));
        let float = types.iter().any(typed) || args.iter().any(float_word);
        let target = named.3.filter(|_| float).unwrap_or(named.2);
        let found = self.decls.callee(target, Span::new(0, 0))?;
        if types.iter().any(|ty| ty.int() == Some(Int::U64)) {
            self.decls.refuse(span, UNSIGNED);
        }
        if types
            .iter()
            .any(|ty| matches!(ty, Ty::Is(ty) if single(ty)))
        {
            self.decls.refuse(span, SINGLE);
        }
        // A whole number that the source writes is the float of a float place.
        if float && types.iter().any(|ty| ty.int().is_some()) {
            self.decls.refuse(span, MIXED);
        }
        if float && named.3.is_none() {
            self.decls.refuse(span, INTEGERS);
        }
        *callee = target.to_string();
        self.changed = true;
        Some(found)
    }
}

#[cfg(feature = "cross-module-imports")]
pub(crate) use places::targets;

#[cfg(feature = "cross-module-imports")]
mod places {
    use std::collections::BTreeMap;

    use super::super::super::lowering_table;
    use crate::ast::{Module, Node};
    use crate::eval::type_aliases::LocalTypeAliases;

    /// Each call by its place in the text, with the name this pass gives it.
    pub(crate) fn targets(module: &Module) -> Vec<(usize, String)> {
        let aliases = LocalTypeAliases::new(&module.items);
        let _aliases = aliases.install();
        crate::eval::callees::install(module, &aliases);
        let (typed, _) = lowering_table(module).elaborate(module);
        let mut found = BTreeMap::new();
        for item in typed.iter().flat_map(|module| &module.items) {
            crate::type_checker::nerve_walk::walk(item, &mut |node| {
                if let Node::Call { callee, span, .. } = node {
                    found.insert(span.start(), callee.clone());
                }
            });
        }
        found.into_iter().collect()
    }
}
