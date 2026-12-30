// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Operands that have no meaning for their operator or their declared type: a
//! float in a bit or truth operator, an integer struct field mixed with a float,
//! an index into a number, and a tensor literal with another number of elements than its shape.

#[cfg(feature = "std-surface")]
use super::slice_abi::stored::wide::place_fault;
use super::{
    AggShape, CALL_ARITY_CODE, ClassCtx, Pretty, ScalarClass, confident_scalar_class,
    diag_from_span,
};
use crate::ast::{Literal, Node, TypeAnn};

/// What each `E2001` refusal of this file says, so that `mindc test` can keep it.
const NO_ELEMENTS: &str = "has no elements";
#[cfg(feature = "std-surface")]
const LENGTH: &str = "tensor literal length mismatch";

/// The diagnostics of one file that `mindc test` enforces as the builds do.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn in_test_too(diag: &Pretty) -> bool {
    diag.code == super::MIXED_CLASS_BINOP_CODE
        || [NO_ELEMENTS, LENGTH]
            .iter()
            .any(|said| diag.message.contains(said))
}

/// The class of one side of a binary operator: the confident class, or the
/// declared class of a struct field.
pub(super) fn operand_class(node: &Node, ctx: &ClassCtx) -> Option<ScalarClass> {
    confident_scalar_class(node, ctx).or_else(|| match node {
        Node::Paren(inner, _) => operand_class(inner, ctx),
        #[cfg(feature = "std-surface")]
        Node::FieldAccess { field, span, .. } => {
            super::struct_bindings::field_of(&super::method_receiver_type(*span)?, field)?
        }
        _ => None,
    })
}

/// The operand rules of this file for `node` itself, not for the nodes below it.
pub(super) fn check(
    node: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    no_float(node, ctx, src, file, errs);
    no_log_of_integer(node, ctx, src, file, errs);
    if let Node::IndexAccess { receiver, .. } = node {
        no_index_of_number(receiver, ctx, src, file, errs);
    }
}

/// The built-in `log` of an integer: no back end has it. A `log` of the program wins.
fn no_log_of_integer(
    node: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Node::Call { callee, args, span } = node else {
        return;
    };
    let [arg] = args.as_slice() else {
        return;
    };
    if callee != "log" || confident_scalar_class(arg, ctx) != Some(ScalarClass::Int) {
        return;
    }
    #[cfg(feature = "cross-module-imports")]
    if super::cm_lookup_fn(callee).is_some() {
        return;
    }
    if super::intra_lookup_fn(callee).is_some() {
        return;
    }
    let message = "`log` takes a float or a tensor, not an integer: write `log(x as f64)`";
    errs.push(diag_from_span(
        src,
        file,
        message.to_string(),
        *span,
        "E2006",
    ));
}

/// A float is no bit pattern and no truth value: each float operand of `node` is refused. The
/// operator decides what to write instead.
fn no_float(node: &Node, ctx: &ClassCtx, src: &str, file: Option<&str>, errs: &mut Vec<Pretty>) {
    let bits = "a bit operator takes integers, and this operand is a float; write `x as i64`";
    let truth = "`&&`, `||` and `!` take a truth value, and this operand is a float; write a comparison (`x != 0.0`)";
    let (message, operands) = match node {
        #[cfg(feature = "std-surface")]
        Node::Bitwise { left, right, .. } => (bits, vec![left, right]),
        Node::BitNot { operand, .. } => (bits, vec![operand]),
        Node::Logical { left, right, .. } => (truth, vec![left, right]),
        Node::Not { operand, .. } => (truth, vec![operand]),
        _ => return,
    };
    for operand in operands {
        if operand_class(operand, ctx) == Some(ScalarClass::Float) {
            errs.push(diag_from_span(
                src,
                file,
                message.to_string(),
                operand.span(),
                super::MIXED_CLASS_BINOP_CODE,
            ));
        }
    }
}

/// The provable aggregate shape of a `let`/`assign` RHS, or `None` when the RHS
/// is not a literal aggregate. ONLY a direct tuple / array literal yields a
/// shape — a call result, ident alias, param, or any other expression stays
/// `None`, so E2620/E2621 can never fire on a non-provable aggregate.
pub(super) fn agg_shape_of(value: &Node) -> Option<AggShape> {
    match value {
        Node::Tuple { elements, .. } => Some(AggShape::Tuple {
            arity: elements.len(),
        }),
        Node::ArrayLit { elements, .. } => Some(AggShape::Array {
            len: elements.len() as u32,
        }),
        _ => None,
    }
}

/// What a `let` binds: a literal aggregate or one number. A tensor or array annotation makes
/// the number a fill, so only a scalar annotation or none counts.
pub(super) fn shape_of(ann: Option<&TypeAnn>, value: &Node) -> Option<AggShape> {
    let scalar = match ann {
        Some(ann) => super::scalar_class_of_ann(ann).is_some(),
        None => true,
    };
    let number = matches!(value, Node::Lit(Literal::Int(_) | Literal::Float(_), _));
    agg_shape_of(value).or_else(|| (scalar && number).then_some(AggShape::Number))
}

/// An index into a name that is bound to one number reads nothing.
fn no_index_of_number(
    receiver: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Node::Lit(Literal::Ident(name), span) = receiver else {
        return;
    };
    if matches!(ctx.aggs.get(name), Some(AggShape::Number)) {
        errs.push(diag_from_span(
            src,
            file,
            format!("`{name}` is one number and {NO_ELEMENTS}; index an array or a tensor, or write `{name}` alone"),
            *span,
            super::TYPE_ERR_CODE,
        ));
    }
}

/// A tensor literal has as many numbers as its shape says (a nested one is judged by lowering).
/// A number that its element type does not hold is refused.
#[cfg(feature = "std-surface")]
pub(super) fn tensor_literal(
    name: &str,
    dtype: &str,
    dims: &[String],
    value: &Node,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut literal = value;
    while let Node::Paren(inner, _) = literal {
        literal = inner;
    }
    let Node::ArrayLit { elements, .. } = literal else {
        return;
    };
    let count = dims
        .iter()
        .try_fold(1u64, |n, d| n.checked_mul(d.parse().ok()?));
    let flat = !elements.iter().any(|e| matches!(e, Node::ArrayLit { .. }));
    if let Some(count) = count {
        if flat && !dims.is_empty() && !elements.is_empty() && count != elements.len() as u64 {
            errs.push(diag_from_span(
                src,
                file,
                format!(
                    "{LENGTH} for `{name}`: the shape has {count} elements but the literal has {}; write {count} elements",
                    elements.len()
                ),
                literal.span(),
                super::TYPE_ERR_CODE,
            ));
        }
    }
    element_literals(dtype, elements, src, file, errs);
}

/// Report each literal that the element type `dtype` of a tensor does not hold.
#[cfg(feature = "std-surface")]
fn element_literals(
    dtype: &str,
    elements: &[Node],
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let ty = TypeAnn::Named(dtype.to_string());
    for element in elements {
        if let Node::ArrayLit { elements, .. } = element {
            element_literals(dtype, elements, src, file, errs);
        } else if let Some((message, code)) = place_fault(element, &ty, src) {
            let mut found = diag_from_span(src, file, message, element.span(), code);
            if crate::diagnostics::only_warns(code) {
                found.severity = crate::diagnostics::Severity::Warning;
            }
            errs.push(found);
        }
    }
}

/// A bound of a counting loop is an integer. No back end builds a float one.
pub(super) fn range_bounds(
    node: &Node,
    ctx: &ClassCtx,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let Node::For { start, end, .. } = node else {
        return;
    };
    for bound in [start, end] {
        if confident_scalar_class(bound, ctx) == Some(ScalarClass::Float) {
            let message = "a bound of a range is a float, not an integer; write it `as i64`";
            errs.push(diag_from_span(
                src,
                file,
                message.to_string(),
                bound.span(),
                CALL_ARITY_CODE,
            ));
        }
    }
}
