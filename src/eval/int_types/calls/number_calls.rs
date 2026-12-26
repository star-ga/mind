// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call of `abs`, `min`, `max`, `pow`, `gcd` or `clamp` that nothing else declares is a call
//! of a function of `std.num`: the integer pass writes its name, for the types of the
//! arguments. The lowering and the evaluator run this pass, so both run the same function.

use std::collections::BTreeMap;

use super::super::ty::{Int, Ty, is_float};
use super::super::{Declared, Engine, Typer, lowering_table};
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;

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

/// An intrinsic that gives an `f64`: the pass has no declaration of its result.
fn float_word(arg: &Node) -> bool {
    matches!(arg, Node::Call { callee, .. }
        if callee == "__mind_bits_to_f64" || callee == "__mind_conv_f64")
}

impl Typer<'_> {
    /// The declaration of the `std.num` function that the call means, with its name written
    /// into `callee`. `None`: the call is not one of the six, or an argument is no number.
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
        let target = named.float.filter(|_| float).unwrap_or(named.int);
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
        if float && named.float.is_none() {
            self.decls.refuse(span, INTEGERS);
        }
        *callee = target.to_string();
        self.changed = true;
        Some(found)
    }
}

/// Where `module` calls a number function that the pass names, and that name: by the place of
/// the call in the text. The native build writes the name there, as its compiler reads text.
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
