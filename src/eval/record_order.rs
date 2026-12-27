// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The values of a record literal run as written.
//!
//! The stores go in declared order, and each value ran just before its store. So
//! `P { y: next(c), x: next(c) }` ran the value of `x` first. When that order can be seen, the
//! values run first, as written, and the stores follow.

use std::collections::BTreeMap;

use super::{HashMap, LoweringContext, coerce_enum_field_to_bits, lower_expr};
use crate::ast::{self, StructLitField, TypeAnn};
use crate::eval::operand_order::run_once::{acts, reads_place, seen, stops};
use crate::ir::{IRModule, Instr, ValueId};

/// The values of `written` by field name, evaluated in written order. Empty when the declared
/// order shows the same: then each value is evaluated at its store.
pub(super) fn early<'a>(
    written: &'a [StructLitField],
    declared: &[&str],
    mut value: impl FnMut(&'a StructLitField) -> ValueId,
) -> BTreeMap<&'a str, ValueId> {
    let mut places = BTreeMap::new();
    for (place, name) in declared.iter().enumerate() {
        places.entry(*name).or_insert(place);
    }
    let at = |field: &StructLitField| places.get(field.name.as_str()).copied();
    let ordered: Vec<_> = written.iter().map(|field| (at(field), field)).collect();
    // Two values that can both stop the program: the first one written does.
    let clash = |a: &StructLitField, b: &StructLitField| {
        let (a, b) = (&a.value, &b.value);
        acts(a) && (seen(b) || reads_place(b))
            || acts(b) && (seen(a) || reads_place(a))
            || stops(a) && stops(b)
    };
    let in_order = !ordered.iter().enumerate().any(|(i, (first_at, first))| {
        ordered[i + 1..].iter().any(|(then_at, then)| {
            matches!((first_at, then_at), (Some(f), Some(t)) if t < f) && clash(first, then)
        })
    });
    let mut done = BTreeMap::new();
    if !in_order {
        for field in written.iter().filter(|field| at(field).is_some()) {
            done.entry(field.name.as_str())
                .or_insert_with(|| value(field));
        }
    }
    done
}

/// The values of a struct variant in declared order; a field that is not written is 0.
#[allow(clippy::too_many_arguments)]
pub(super) fn variant(
    written: &[StructLitField],
    order: &[String],
    types: Option<&Vec<TypeAnn>>,
    ir: &mut IRModule,
    env: &HashMap<String, ValueId>,
    struct_env: &HashMap<String, String>,
    receiver_types: &HashMap<ast::Span, String>,
    context: &mut LoweringContext,
) -> Vec<ValueId> {
    let declared: Vec<&str> = order.iter().map(String::as_str).collect();
    let mut lower = |field: &StructLitField, ir: &mut IRModule| {
        let slot = declared.iter().position(|name| *name == field.name);
        let ty = slot.and_then(|at| types.and_then(|all| all.get(at)));
        let coerced = coerce_enum_field_to_bits(field.value.clone(), ty, field.value.span());
        lower_expr(&coerced, ir, env, struct_env, receiver_types, context)
    };
    let done = early(written, &declared, |field| lower(field, ir));
    let mut values = Vec::with_capacity(declared.len());
    for name in &declared {
        values.push(match written.iter().find(|field| field.name == *name) {
            Some(field) => done.get(*name).copied().unwrap_or_else(|| lower(field, ir)),
            None => {
                let zero = ir.fresh();
                ir.instrs.push(Instr::ConstI64(zero, 0));
                zero
            }
        });
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{Literal, Node, Span};

    /// Each pair of fields asks for two places. A search of the list for each of them made 27
    /// thousand million steps for 3,000 fields.
    #[test]
    fn a_record_with_many_fields_is_ordered_in_a_moment() {
        let field = |at: usize| StructLitField {
            name: format!("a_field_with_a_long_name_{at}"),
            value: Node::Lit(Literal::Int(at as i64), Span::new(0, 0)),
            span: Span::new(0, 0),
        };
        let written: Vec<_> = (0..3000).map(field).collect();
        let declared: Vec<_> = written.iter().map(|field| field.name.as_str()).collect();
        let start = std::time::Instant::now();
        let done = early(&written, &declared, |_| unreachable!("no value acts"));
        assert!(done.is_empty());
        let time = start.elapsed();
        assert!(time.as_secs() < 5, "{time:?}");
    }
}
