// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a constant, `const SUM: i64 = K + 1`.
//!
//! The loose inference gives a plain literal 32 bits and a constant of another module 64 bits,
//! and it refuses two operands of different types. In a function a literal takes the type of the
//! operand beside it (`arith` of `eval::int_types`). The value of a constant follows that rule
//! too: a value that the loose inference refuses is read again here, with the declared types.
//! Two types that meet stay refused, and so does a value that divides by zero.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

pub(crate) mod cycles;

use std::cell::RefCell;

use super::slice_abi::{const_record, resolve_fully};
use super::{TypeEnv, TypeErrSpan, ValueType, infer_expr, nerve_walk, valuetype_from_ann};
use crate::ast::{BinOp, BitOp, Literal, MatchArm, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::declared_width::{apply_narrow_kind, narrow_scalar_kind};
use crate::eval::int_types::{Int, Ty, arith, element, is_float};
use crate::opt::fold::const_int;
#[cfg(feature = "cross-module-imports")]
use crate::project::active_module_table::owned_consts;

type Inferred = Result<(ValueType, Span), TypeErrSpan>;

thread_local! {
    /// The values of the file that only the second reading accepts.
    static REREAD: RefCell<Vec<Span>> = const { RefCell::new(Vec::new()) };
}

/// [`read_again`]; a value that divides by zero is none, whatever its type is.
pub(super) fn infer(
    value: &Node,
    ann: Option<&TypeAnn>,
    module: &Module,
    env: &TypeEnv,
    loose: Inferred,
) -> Inferred {
    let found = read_again(value, ann, module, env, loose)?;
    with_a_value(value, module, found)
}

/// [`with_a_value`] for a value that the first reading takes. One with a written width, `5i64` or
/// `x as i64`, is judged where it runs: the program stops at the division.
pub(super) fn taken(value: &Node, module: &Module, found: (ValueType, Span)) -> Inferred {
    if nerve_walk::any(value, &|node| matches!(node, Node::As { .. })) {
        return Ok(found);
    }
    with_a_value(value, module, found)
}

/// `found`, unless the value divides by zero and is none.
fn with_a_value(value: &Node, module: &Module, found: (ValueType, Span)) -> Inferred {
    match divided_by_zero(value, module, &mut { NAMES }) {
        Some(span) => Err(TypeErrSpan {
            msg: "this constant has no value: it divides by zero".to_string(),
            span,
        }),
        None => Ok(found),
    }
}

/// How many names one value may read, so that no chain of constants takes long.
const NAMES: u32 = 256;

/// The division by zero that the evaluation of `value` always reaches.
fn divided_by_zero(value: &Node, module: &Module, names: &mut u32) -> Option<Span> {
    match value {
        // The right side does not run after `false &&` and `true ||`.
        Node::Logical { left, .. } => divided_by_zero(left, module, names),
        // Nor does a branch that is not taken.
        Node::If { cond, .. } => divided_by_zero(cond, module, names),
        // Of a `match` the matched value runs, and the arm that a number surely takes.
        Node::Match {
            scrutinee, arms, ..
        } => divided_by_zero(scrutinee, module, names).or_else(|| {
            let taken = taken_arm(scrutinee, arms, module, names)?;
            divided_by_zero(taken, module, names)
        }),
        Node::Binary {
            op,
            left,
            right,
            span,
        } => {
            let divides = matches!(op, BinOp::Div | BinOp::Mod);
            if divides && whole(right, module, names) == Some(0) {
                return Some(*span);
            }
            divided_by_zero(left, module, names).or_else(|| divided_by_zero(right, module, names))
        }
        _ => {
            let mut found = None;
            nerve_walk::for_each_child(value, &mut |child| {
                found = found.or_else(|| divided_by_zero(child, module, names));
            });
            found
        }
    }
}

/// The arm that the matched value `of` surely takes, when it is a number; `None` in doubt.
fn taken_arm<'a>(
    of: &Node,
    arms: &'a [MatchArm],
    module: &Module,
    names: &mut u32,
) -> Option<&'a Node> {
    let number = whole(of, module, names)?;
    for arm in arms.iter().take_while(|arm| arm.guard.is_none()) {
        match &arm.pattern {
            Pattern::Literal(Literal::Int(other)) if *other != number => {}
            Pattern::Literal(Literal::Int(_)) | Pattern::Wildcard => return Some(&arm.body),
            // A binding takes each number; a name that is a constant would be read as that.
            Pattern::Ident(name) if const_record(name, 0).is_none() => return Some(&arm.body),
            _ => return None,
        }
    }
    None
}

/// The number of `value`, with the constants that it reads; `None` in doubt.
fn whole(value: &Node, module: &Module, names: &mut u32) -> Option<i64> {
    match value {
        Node::Lit(Literal::Ident(name), span) => {
            *names = names.checked_sub(1)?;
            let own = module
                .items
                .iter()
                .any(|item| matches!(item, Node::Const { name: own, .. } if own == name));
            // `lib.K` beside an own `K`: the lookup by name gives the own one.
            if own && with_module(*span, name) {
                return None;
            }
            let (_, value) = const_record(name, 0)?;
            // The names in a value of another module are not the ones of this module.
            match own {
                true => whole(&value, module, names),
                false => const_int(&value),
            }
        }
        Node::Paren(inner, _) => whole(inner, module, names),
        Node::Neg { operand, .. } => whole(operand, module, names)?.checked_neg(),
        // Zero is zero in each type; another number may change.
        Node::As { expr, .. } => whole(expr, module, names).filter(|number| *number == 0),
        Node::Binary {
            op, left, right, ..
        } => {
            let left = whole(left, module, names)?;
            let right = whole(right, module, names)?;
            match op {
                BinOp::Add => left.checked_add(right),
                BinOp::Sub => left.checked_sub(right),
                BinOp::Mul => left.checked_mul(right),
                BinOp::Div => left.checked_div(right),
                BinOp::Mod => left.checked_rem(right),
                _ => None,
            }
        }
        _ => const_int(value),
    }
}

/// The type of `value` in a place of the type `ann`; `loose` when two types meet, a literal does
/// not fit, or no declaration gives a type. `module` is the one of the constant.
fn read_again(
    value: &Node,
    ann: Option<&TypeAnn>,
    module: &Module,
    env: &TypeEnv,
    loose: Inferred,
) -> Inferred {
    // A name is a constant of this module, also a later one, or it is visible here. `lib.K` has the
    // type that `lib` declares; beside an own `K` it is visible below that one only.
    let unknown = |node: &Node| {
        let Node::Lit(Literal::Ident(name), span) = node else {
            return false;
        };
        let own = module
            .items
            .iter()
            .any(|item| matches!(item, Node::Const { name: own, .. } if own == name));
        if with_module(*span, name) {
            return env.get(name).is_none();
        }
        !own && (env.get(name).is_none() || bare_type(name).is_none())
    };
    if nerve_walk::any(value, &unknown) {
        return loose;
    }
    let place = ann.map(resolve_fully);
    let is_bool = place.as_ref().is_none_or(|ty| *ty == TypeAnn::ScalarBool);
    let truth = is_bool && is_truth(value, &module.spelling.bool_literals);
    match at(value, place.as_ref()).or(truth.then_some(TypeAnn::ScalarBool)) {
        // An integer type without a `ValueType` of its own has the one of a literal.
        Some(ty) => {
            REREAD.with(|values| values.borrow_mut().push(value.span()));
            Ok((
                valuetype_from_ann(&ty).unwrap_or(ValueType::ScalarI32),
                value.span(),
            ))
        }
        None => loose.or_else(|fault| {
            let ty = below(value, &mut env.clone(), 0);
            ty.map(|ty| (ty, value.span())).ok_or(fault)
        }),
    }
}

/// The type of `value`, which reads a constant below it that declares no type. Another declared
/// type than `i64` ends the search: two types may meet there.
fn below(value: &Node, env: &mut TypeEnv, depth: usize) -> Option<ValueType> {
    let mut known = true;
    nerve_walk::walk(value, &mut |node| {
        let Node::Lit(Literal::Ident(name), span) = node else {
            return;
        };
        if !known || env.get(name).is_some() || with_module(*span, name) {
            return;
        }
        let Some((types, value)) = const_record(name, depth) else {
            return;
        };
        let ty = match types.as_slice() {
            [] => below(&value, env, depth + 1),
            [TypeAnn::ScalarI64] => Some(ValueType::ScalarI64),
            _ => None,
        };
        known = ty.is_some();
        if let Some(ty) = ty {
            env.insert(name.clone(), ty);
        }
    });
    let ty = known.then(|| infer_expr(value, env).ok())?;
    ty.map(|(ty, _)| ty)
}

/// Is `node` a `bool`? `true` is a number in the tree, and `literals` tells the place of each one.
fn is_truth(node: &Node, literals: &[(Span, bool)]) -> bool {
    match node {
        Node::Lit(Literal::Int(_), span) => literals.iter().any(|(at, _)| at == span),
        Node::Paren(inner, _) | Node::Not { operand: inner, .. } => is_truth(inner, literals),
        Node::Logical { left, right, .. }
        | Node::Binary {
            op: BinOp::Eq | BinOp::Ne,
            left,
            right,
            ..
        } if is_truth(left, literals) && is_truth(right, literals) => true,
        _ => typed(node) == Some(Ty::Is(TypeAnn::ScalarBool)),
    }
}

/// Is the name at `span` written with its module, `lib.K`?
fn with_module(_span: Span, _name: &str) -> bool {
    #[cfg(feature = "cross-module-imports")]
    let with = owned_consts::written_owner(_span, _name).is_some();
    #[cfg(not(feature = "cross-module-imports"))]
    let with = false;
    with
}

/// The type of a constant of another module that is written without it.
fn bare_type(_name: &str) -> Option<TypeAnn> {
    #[cfg(feature = "cross-module-imports")]
    let ty = owned_consts::bare_type(_name);
    #[cfg(not(feature = "cross-module-imports"))]
    let ty = None;
    ty
}

fn at(value: &Node, place: Option<&TypeAnn>) -> Option<TypeAnn> {
    let Some(place) = place else {
        return Some(typed(value)?.or_i64().ann());
    };
    if let (Node::ArrayLit { elements, .. }, Ty::Is(of)) = (value, element(Ty::of(place))) {
        let fit = elements.iter().all(|e| at(e, Some(&of)).is_some());
        return fit.then(|| place.clone());
    }
    let own = typed(value)?;
    if *place == TypeAnn::ScalarI64 && own == Ty::Is(TypeAnn::ScalarI32) {
        return Some(TypeAnn::ScalarI64);
    }
    let zero = Node::Lit(Literal::Int(0), value.span());
    Some(beside((&zero, Ty::of(place)), (value, own))?.ann())
}

/// The type of two operands. A literal takes the type beside it when that type holds it.
fn beside(left: (&Node, Ty), right: (&Node, Ty)) -> Option<Ty> {
    let meets = match (&left, &right) {
        ((_, Ty::Lit), (_, Ty::Lit)) => true,
        ((number, Ty::Lit), (_, other)) | ((_, other), (number, Ty::Lit)) => {
            let Ty::Is(ty) = other else { return None };
            match (narrow_scalar_kind(ty), const_int(number)) {
                (Some(kind), number) => number.is_some_and(|n| apply_narrow_kind(n, kind) == n),
                (None, number) if other.int() == Some(Int::U64) => number.is_some_and(|n| n >= 0),
                _ => other.int().is_some(),
            }
        }
        ((_, left), (_, right)) => left == right,
    };
    meets.then(|| arith(left.1, right.1))
}

fn typed(node: &Node) -> Option<Ty> {
    let bool = || Ty::Is(TypeAnn::ScalarBool);
    let whole = |ty: &Ty| *ty == Ty::Lit || ty.int().is_some();
    let number = |ty: &Ty| whole(ty) || matches!(ty, Ty::Is(ty) if is_float(ty));
    let pair = |l: &Node, r: &Node| beside((l, typed(l)?), (r, typed(r)?));
    match node {
        Node::Lit(Literal::Int(_), _) => Some(Ty::Lit),
        Node::Lit(Literal::Float(_), _) => Some(Ty::Is(TypeAnn::ScalarF64)),
        Node::Lit(Literal::Ident(name), span) => {
            let ty = Ty::Is(declared(name, *span)?);
            (number(&ty) || ty == bool()).then_some(ty)
        }
        Node::Paren(inner, _) => typed(inner),
        Node::Neg { operand, .. } => typed(operand).filter(number),
        Node::BitNot { operand, .. } => typed(operand).filter(whole),
        Node::Not { operand, .. } => typed(operand).filter(|ty| *ty == bool()),
        Node::As { expr, ty, .. } => typed(expr)
            .map(|_| Ty::Is(resolve_fully(ty)))
            .filter(number),
        Node::Logical { left, right, .. } => pair(left, right).filter(|ty| *ty == bool()),
        Node::Binary {
            op, left, right, ..
        } => match op {
            BinOp::Eq | BinOp::Ne => pair(left, right).map(|_| bool()),
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                pair(left, right).filter(number).map(|_| bool())
            }
            _ => pair(left, right).filter(number),
        },
        Node::Bitwise {
            op: BitOp::Shl | BitOp::Shr,
            left,
            right,
            ..
        } => {
            typed(right).filter(whole)?;
            typed(left).filter(whole)
        }
        Node::Bitwise { left, right, .. } => pair(left, right).filter(whole),
        _ => None,
    }
}

/// The declared type of the constant `name`; a literal without a declared type is an `i64`.
fn declared(name: &str, _span: Span) -> Option<TypeAnn> {
    #[cfg(feature = "cross-module-imports")]
    if let Some(ty) = owned_consts::type_at(_span, name) {
        return ty;
    }
    // The values of other modules are known to a build, not to `mindc check`: read the types only.
    let Some((types, value)) = const_record(name, 0) else {
        return bare_type(name);
    };
    match types.as_slice() {
        [] => matches!(value, Node::Lit(Literal::Int(_), _)).then_some(TypeAnn::ScalarI64),
        [first, rest @ ..] => rest.iter().all(|ty| ty == first).then(|| first.clone()),
    }
}
