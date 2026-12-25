// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two more places where a signed number meets a `u64`: the order of a constant without a written
//! type and the range of a loop. Each answers for the numbers, as a comparison does (`mixed`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use super::Typer;
use super::decls::constant_type;
use super::mixed::{bound, is_signed, written};
use super::ty::{Int, Ty, above_i64, int_of, through_ref};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};

/// The constants of a module: the declared type and the value of each.
type Constants<'a> = BTreeMap<String, (&'a Option<TypeAnn>, &'a Node)>;

/// `i64` for the constant `name` of `all`, written without a type, when its value is a number
/// below 0 as it is written: `-1`, `(-1)`, the name of such a constant, or `-` before the name of a
/// constant above 0. Arithmetic is no written number. `other` gives the key of a name by its reader.
pub(super) fn signed_constant(
    all: &Constants<'_>,
    other: &dyn Fn(&str, &str) -> String,
    name: &str,
) -> Option<TypeAnn> {
    let named = |reader: &str, next: &str| {
        let reader = other(reader, next);
        let (ty, value) = all.get(&reader)?;
        let own = constant_type(ty, value).and_then(|ty| int_of(&ty));
        (own != Some(Int::U64)).then_some((reader, *value))
    };
    let below = sign(all.get(name)?.1, name, &named, all.len()) == Some(Ordering::Less);
    below.then_some(TypeAnn::ScalarI64)
}

/// The open constant that a reader names: its key and its value.
type Named<'f, 'a> = &'f dyn Fn(&str, &str) -> Option<(String, &'a Node)>;

fn sign<'a>(value: &'a Node, reader: &str, named: Named<'_, 'a>, left: usize) -> Option<Ordering> {
    match value {
        // A chain is at most as long as the list: a circle ends here.
        Node::Lit(Literal::Ident(name), _) if left > 0 => {
            let (reader, value) = named(reader, name)?;
            sign(value, &reader, named, left - 1)
        }
        Node::Paren(inner, _) => sign(inner, reader, named, left),
        Node::Neg { operand, .. } => sign(operand, reader, named, left).map(Ordering::reverse),
        other => written(other),
    }
}

/// [`signed_constant`] of a constant of another module, which the lowering inlines.
pub(super) fn imported_below_zero(name: &str) -> bool {
    let mut next = crate::ir::module_const_value(name);
    let mut below = false;
    // A circle of constants is refused elsewhere: it ends here.
    for _ in 0..64 {
        match next {
            Some(Node::Paren(inner, _)) => next = Some(*inner),
            Some(Node::Neg { operand, .. }) => {
                below = !below;
                next = Some(*operand);
            }
            Some(Node::Lit(Literal::Ident(name), _)) => next = crate::ir::module_const_value(&name),
            Some(other) => {
                let found = written(&other).map(|s| if below { s.reverse() } else { s });
                return found == Some(Ordering::Less);
            }
            None => return false,
        }
    }
    false
}

impl Typer<'_> {
    /// The range of a loop with a `u64` bound and a signed one runs the turns of the two numbers.
    /// With a signed start the variable is an `i64`; with a `u64` start it stays a `u64`. A signed
    /// side that is a known number of at least 0 changes nothing.
    pub(super) fn mixed_range(
        &mut self,
        start: &mut Node,
        from: &Ty,
        end: &mut Node,
        to: &Ty,
    ) -> Option<Ty> {
        let unsigned = |node: &Node, ty: &Ty| {
            through_ref(ty.clone()).int() == Some(Int::U64) || (*ty == Ty::Lit && above_i64(node))
        };
        let signed = |node: &Node, ty: &Ty| {
            let is = is_signed(&through_ref(ty.clone()))
                || (*ty == Ty::Lit && written(node) == Some(Ordering::Less));
            is && !above_i64(node) && !self.number(node).is_some_and(|n| n >= 0)
        };
        let signed_start = signed(start, from) && unsigned(end, to);
        if !signed_start && !(unsigned(start, from) && signed(end, to)) {
            return None;
        }
        let span = end.span();
        self.mixed.names += 1;
        let name = format!("__mind_range_{}", self.mixed.names);
        let read = || Node::Lit(Literal::Ident(name.clone()), span);
        let number = |n: i64| Node::Lit(Literal::Int(n), span);
        let value = std::mem::replace(end, number(0));
        // The end as an `i64`: below 0 it is a signed number below 0, or a `u64` above `i64::MAX`.
        let (below, rest, ty) = match signed_start {
            true => (number(i64::MAX), read(), TypeAnn::ScalarI64),
            false => {
                // The sign of `start` decides how the loop compares.
                self.show_unsigned(start);
                let ty = TypeAnn::Named("u64".to_string());
                (number(0), cast(read(), ty.clone(), span), ty)
            }
        };
        let capped = Node::If {
            cond: Box::new(Node::Binary {
                op: BinOp::Lt,
                left: Box::new(read()),
                right: Box::new(number(0)),
                span,
            }),
            then_branch: vec![below],
            else_branch: Some(vec![rest]),
            span,
        };
        *end = bound(
            Box::new(cast(value, TypeAnn::ScalarI64, span)),
            name,
            capped,
            span,
        );
        self.changed = true;
        Some(Ty::Is(ty))
    }
}

fn cast(value: Node, ty: TypeAnn, span: Span) -> Node {
    Node::As {
        expr: Box::new(value),
        ty,
        span,
    }
}
