// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001: the parts of an `Option`, a `Result`, a fixed array, a map or a set fit the parts of
//! the type of its place. The value goes there as a whole, so no part is cut to the narrower
//! type: an `Option<i64>` of 300 in a place of the type `Option<u8>` held a `u8` of 300.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::StructFieldTypes;
use super::addresses::{Held, Slip};
use super::foreign::Constant;
use super::kinds::{Kind, kind_of};
use super::static_call::STATIC_ARGUMENT;
use super::types::{Ty, integer, is_float};
use super::uses::plain as unparen;
use super::{Stores, Want};
use crate::ast::{Literal, Node, TypeAnn};
use crate::doc::render_type;
use crate::eval::int_types::generics::HOLE;
use crate::type_checker::TYPE_ERR_CODE;

/// The first two parts of `want` and `found` of which the first does not hold each value of the
/// second. A part of the same width and the other sign, and one that is not known, is none.
fn unfit<'t>(
    want: &'t TypeAnn,
    found: &'t TypeAnn,
    fields: &StructFieldTypes,
) -> Option<(&'t TypeAnn, &'t TypeAnn)> {
    match (want, found) {
        (TypeAnn::Ref { target, .. }, found) => return unfit(target, found, fields),
        (want, TypeAnn::Ref { target, .. }) => return unfit(want, target, fields),
        (
            TypeAnn::Array { element: a, .. } | TypeAnn::Slice { element: a, .. },
            TypeAnn::Array { element: b, .. } | TypeAnn::Slice { element: b, .. },
        ) => return unfit(a, b, fields),
        (
            TypeAnn::Generic { name: a, args },
            TypeAnn::Generic {
                name: b,
                args: others,
            },
        ) if a == b => {
            let mut parts = args.iter().zip(others);
            return parts.find_map(|(a, b)| unfit(a, b, fields));
        }
        _ => {}
    }
    let text = |ty: &TypeAnn| kind_of(ty, fields) == Some(Kind::Text);
    let number = |ty: &TypeAnn| integer(ty).is_some() || is_float(ty);
    let fits = match (integer(want), integer(found)) {
        (Some(a), Some(b)) => a.holds(b) || a.bits == b.bits,
        (None, None) if is_float(want) && is_float(found) => want == found,
        _ if number(want) && number(found) => false,
        _ => !(text(want) && number(found) || number(want) && text(found)),
    };
    (!fits).then_some((want, found))
}

/// The written numbers of a value against the type of its place.
enum Parts {
    Fit,
    /// This one does not fit.
    Over(i128),
    Unknown,
}

/// Does the source write the parts of `node` here? Then each part was judged at its own place.
fn written_here(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => written_here(inner),
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            written_here(left) && written_here(right)
        }
        Node::Call { callee, .. } => matches!(callee.as_str(), "Some" | "Ok" | "Err"),
        Node::ArrayLit { .. }
        | Node::MapLit { .. }
        | Node::SetLit { .. }
        | Node::Tuple { .. }
        | Node::As { .. } => true,
        _ => false,
    }
}

/// The type `ty` of a later payload without its integer types of 8, 16 or 32 bits, in a tuple, a list and
/// an inner sum too: in 0.10 such a payload has no width (`int_types`, `later_sum`).
fn without_width(ty: &TypeAnn) -> TypeAnn {
    let each = |parts: &[TypeAnn]| parts.iter().map(without_width).collect();
    match ty {
        ty if integer(ty).is_some_and(|int| int.bits < 64) => TypeAnn::Named(HOLE.to_string()),
        TypeAnn::Tuple { elements } => TypeAnn::Tuple {
            elements: each(elements),
        },
        TypeAnn::Array { element, length } => TypeAnn::Array {
            element: Box::new(without_width(element)),
            length: *length,
        },
        TypeAnn::Slice { element, mutable } => TypeAnn::Slice {
            element: Box::new(without_width(element)),
            mutable: *mutable,
        },
        TypeAnn::Generic { name, args }
            if matches!(&name[..], "Option" | "Result" | "array" | "Vec") =>
        {
            TypeAnn::Generic {
                name: name.clone(),
                args: each(args),
            }
        }
        _ => ty.clone(),
    }
}

/// `old` with the parts of `new` where it has none.
fn filled(old: &TypeAnn, new: &TypeAnn) -> TypeAnn {
    match (old, new) {
        (TypeAnn::Named(hole), new) if hole == HOLE => new.clone(),
        (
            TypeAnn::Generic { name, args },
            TypeAnn::Generic {
                name: other,
                args: others,
            },
        ) if name == other => {
            let sum = matches!(&name[..], "Option" | "Result");
            let others: Vec<_> = (others.iter())
                .map(|ty| if sum { without_width(ty) } else { ty.clone() })
                .collect();
            let mut parts: Vec<_> = args
                .iter()
                .zip(&others)
                .map(|(a, b)| filled(a, b))
                .collect();
            parts.extend(others.iter().skip(args.len()).cloned());
            TypeAnn::Generic {
                name: name.clone(),
                args: parts,
            }
        }
        (old, _) => old.clone(),
    }
}

/// Are `parts` the payloads at one place of the sums `want` and `found`, also of a sum in one?
fn is_payload(want: &TypeAnn, found: &TypeAnn, parts: (&TypeAnn, &TypeAnn)) -> bool {
    let (TypeAnn::Generic { name, args }, TypeAnn::Generic { args: others, .. }) = (want, found)
    else {
        return false;
    };
    let mut each = args.iter().zip(others);
    matches!(&name[..], "Option" | "Result")
        && each.any(|(a, b)| (a, b) == parts || is_payload(a, b, parts))
}

impl Stores<'_> {
    /// What is wrong with a part of `node`, a value of the type `found` that goes into its place as
    /// a whole. A value whose parts the source writes is judged by them.
    pub(super) fn part_fault(&self, node: &Node, found: &Ty, want: Want) -> Option<Slip> {
        let (Ty::Is(found), false) = (found, written_here(node)) else {
            return None;
        };
        let whole = matches!(
            kind_of(want.ty, self.fields),
            Some(Kind::Sum | Kind::List | Kind::Map | Kind::Set)
        );
        let (a, b) = unfit(want.ty, found, self.fields).filter(|_| whole)?;
        let (part, of) = (render_type(a), render_type(b));
        let (sure, why) = match self.known_parts(node, want) {
            Parts::Fit => return None,
            Parts::Over(n) => (
                true,
                format!(
                    "its part {n} does not fit the type `{part}`; write `{n} as {part}` for the low bits"
                ),
            ),
            Parts::Unknown => {
                // The bits of a float are no integer, and no address fits 32 bits.
                let small = |ty: &TypeAnn| integer(ty).is_some_and(|int| int.bits < 64);
                let text = |ty: &TypeAnn| kind_of(ty, self.fields) == Some(Kind::Text);
                // The build makes a float of the integer in an `Option` or a `Result`.
                let made =
                    is_float(a) && integer(b).is_some() && is_payload(want.ty, found, (a, b));
                let sure = is_float(a) || is_float(b) || text(a) && small(b) || text(b) && small(a);
                let sure = sure && !made;
                // No build takes a float payload, so the cast stands at the read.
                let cast = match made {
                    true => format!(" and write the cast where the value is read, `x as {part}`"),
                    false => format!(", or write each part with a cast, `(x as {part})`"),
                };
                let why = format!(
                    "a part of the type `{of}` can hold what the type `{part}` does not; give the \
                     place the type `{}`{cast}",
                    render_type(found)
                );
                (sure, why)
            }
        };
        let message = format!(
            "{} of type `{}` gets this value of type `{}` as a whole: {why}",
            want.place,
            render_type(want.ty),
            render_type(found)
        );
        Some(Slip {
            sure,
            message,
            code: TYPE_ERR_CODE,
        })
    }

    /// The parts of `node`, a name of a literal that nothing changes, against the type of its place.
    fn known_parts(&self, node: &Node, want: Want) -> Parts {
        let Node::Lit(Literal::Ident(name), span) = unparen(node) else {
            return Parts::Unknown;
        };
        let value = match self.bound(name) {
            // The function that gets the list here can change it, and so can another one before.
            Some(bound) => {
                let given = self.captured.uses.given.get(name).copied().unwrap_or(0);
                let here = usize::from(matches!(want.place, "an argument" | STATIC_ARGUMENT));
                bound.literal.clone().filter(|_| given <= here)
            }
            None => self.module_value(name, *span),
        };
        value.map_or(Parts::Unknown, |value| self.judge_parts(&value, want.ty))
    }

    fn judge_parts(&self, value: &Node, want: &TypeAnn) -> Parts {
        let all = |parts: &[Node], ty: &TypeAnn| {
            let each = parts.iter().map(|part| self.judge_parts(part, ty));
            each.fold(Parts::Fit, |all, part| match (all, part) {
                (Parts::Over(n), _) | (_, Parts::Over(n)) => Parts::Over(n),
                (Parts::Unknown, _) | (_, Parts::Unknown) => Parts::Unknown,
                _ => Parts::Fit,
            })
        };
        match (unparen(value), want) {
            (
                Node::ArrayLit { elements, .. },
                TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. },
            ) => all(elements, element),
            (Node::ArrayLit { elements, .. }, TypeAnn::Generic { args, .. }) if args.len() == 1 => {
                all(elements, &args[0])
            }
            (Node::Call { callee, args, .. }, TypeAnn::Generic { args: types, .. }) => {
                let ty = types.get(usize::from(callee == "Err"));
                ty.map_or(Parts::Unknown, |ty| all(args, ty))
            }
            (part, ty) => {
                let number = self.constant(part, 0).map(Constant::number);
                let Some((n, int)) = number.zip(integer(ty)) else {
                    return Parts::Unknown;
                };
                let top = 1i128 << (int.bits - u32::from(int.signed));
                let low = if int.signed { -top } else { 0 };
                if (low..top).contains(&n) {
                    Parts::Fit
                } else {
                    Parts::Over(n)
                }
            }
        }
    }

    /// `value`, the first value of `name`, when it is a literal whose parts nothing changes.
    pub(super) fn literal_of(&self, name: &str, value: &Node, mutable: bool) -> Option<Node> {
        let literal = match unparen(value) {
            Node::ArrayLit { .. } => true,
            Node::Call { callee, .. } => matches!(callee.as_str(), "Some" | "Ok" | "Err"),
            _ => false,
        };
        let stays =
            !mutable && !self.assigned.contains(name) && !self.captured.uses.changed.contains(name);
        (literal && stays).then(|| value.clone())
    }

    /// What is known of the value of the name that was just bound.
    pub(super) fn fix(&mut self, constant: Option<Constant>, held: Held, literal: Option<Node>) {
        let bound = self.names.last_mut().expect("the name just bound");
        (bound.constant, bound.held, bound.literal) = (constant, held, literal);
    }

    /// The name `name` gets `value` of the type `found`: it can carry an address from here on, and
    /// `None`, without a written type, gets the type of what comes later.
    pub(super) fn taken(&mut self, name: &str, value: &Node, found: &Ty) {
        let held = self.held(value);
        let mut names = self.names.iter_mut().rev();
        let Some(bound) = names.find(|bound| bound.name == name) else {
            return;
        };
        if bound.held != Held::Address {
            bound.held = held;
        }
        if let (false, Ty::Is(old), Ty::Is(new)) = (bound.written, &bound.ty, found) {
            bound.ty = Ty::Is(filled(old, new));
        }
    }
}
