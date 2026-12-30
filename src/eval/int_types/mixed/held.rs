// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does a place hold a value? The place is a number, or a tuple or a sum with numbers in it, and the value
//! is judged part by part. A number behind a group, a block, an `if` or a `match` has the type of the place
//! as one that stands there alone, and so has each number of a calculation of literals.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::asked::is_length;
use super::counted::Origin;
use super::unheld::{Form, What, name_of};
use super::ways::payload_of;
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};
use crate::eval::int_types::ty::{Int, Ty, element, payload};
use crate::eval::int_types::{Engine, Typer};

/// How a refusal of a place reads, and how the place is judged.
#[derive(Clone)]
pub(super) struct How {
    pub(super) form: Form,
    pub(super) origin: Origin,
    /// A `u64` does not fit into an `i64`: no later rule reads the sign of the place.
    wide: bool,
    /// The value is one of several, and its type is that of them all: judge its numbers alone.
    one_way: bool,
    /// The place is a part of a tuple, or of a sum in a payload.
    pub(super) part: bool,
}

impl How {
    pub(super) fn new(form: Form, origin: Origin) -> Self {
        How {
            form,
            origin,
            wide: false,
            one_way: false,
            part: false,
        }
    }

    pub(super) fn with_wide(self) -> Self {
        How { wide: true, ..self }
    }
}

/// The expressions that give a group, a block, an `if` or a `match` its value.
pub(super) fn ends(value: &Node) -> Vec<&Node> {
    fn list(stmts: &[Node]) -> Vec<&Node> {
        stmts.last().map(ends).unwrap_or_default()
    }
    match value {
        Node::Paren(inner, _) => ends(inner),
        Node::Block { stmts, .. } => list(stmts),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => [list(then_branch), list(other)].concat(),
        Node::Match { arms, .. } => arms.iter().flat_map(|arm| ends(&arm.body)).collect(),
        // It leaves the place without a value.
        Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => Vec::new(),
        other => vec![other],
    }
}

/// The smallest and the largest number that `node` can give, when it is made of literals only.
pub(super) fn range(node: &Node) -> Option<(i128, i128)> {
    let hull = |all: &[i128]| Some((*all.iter().min()?, *all.iter().max()?));
    match node {
        // The word of a literal above `i64::MAX` is negative.
        Node::Lit(Literal::Int(n), _) if *n < 0 => Some(((*n as u64).into(), (*n as u64).into())),
        Node::Lit(Literal::Int(n), _) => Some(((*n).into(), (*n).into())),
        Node::Paren(inner, _) => range(inner),
        Node::Neg { operand, .. } => range(operand).map(|(low, high)| (-high, -low)),
        Node::BitNot { operand, .. } => range(operand).map(|(low, high)| (!high, !low)),
        Node::Block { .. } | Node::If { .. } | Node::Match { .. } => {
            let all = ends(node).into_iter().map(range);
            let all = all.collect::<Option<Vec<_>>>()?;
            hull(&all.iter().flat_map(|(a, b)| [*a, *b]).collect::<Vec<_>>())
        }
        Node::Binary {
            op, left, right, ..
        } => {
            let ((a, b), (c, d)) = (range(left)?, range(right)?);
            let step = |x: i128, y: i128| match op {
                BinOp::Add => x.checked_add(y),
                BinOp::Sub => x.checked_sub(y),
                BinOp::Mul => x.checked_mul(y),
                BinOp::Div => x.checked_div(y),
                BinOp::Mod if a == b && c == d => x.checked_rem(y),
                _ => None,
            };
            if *op == BinOp::Div && c <= 0 && d >= 0 {
                return None;
            }
            hull(&[step(a, c)?, step(a, d)?, step(b, c)?, step(b, d)?])
        }
        Node::Bitwise {
            op, left, right, ..
        } => {
            let (a, b) = (exact(left)?, exact(right)?);
            let n = match op {
                BitOp::And => a & b,
                BitOp::Or => a | b,
                BitOp::Xor => a ^ b,
                BitOp::Shl if (0..64).contains(&b) => a.checked_mul(1 << b)?,
                BitOp::Shr if (0..64).contains(&b) => a >> b,
                _ => return None,
            };
            Some((n, n))
        }
        _ => None,
    }
}

/// Does the type `int` not hold each number that `node`, made of literals only, can give?
pub(in crate::eval::int_types) fn is_outside(node: &Node, int: Int) -> bool {
    range(node).is_some_and(|(low, high)| !int.holds(low) || !int.holds(high))
}

/// The number that `node` writes.
pub(super) fn exact(node: &Node) -> Option<i128> {
    range(node).and_then(|(low, high)| (low == high).then_some(low))
}

/// The operands of a calculation, and the values of an `if`; a count of a shift is none.
fn operands(node: &Node) -> Vec<&Node> {
    match node {
        Node::Paren(inner, _) => vec![&**inner],
        Node::Neg { operand, .. } | Node::BitNot { operand, .. } => vec![&**operand],
        Node::Bitwise {
            op: BitOp::Shl | BitOp::Shr,
            left,
            ..
        } => vec![&**left],
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            vec![&**left, &**right]
        }
        Node::Block { .. } | Node::If { .. } | Node::Match { .. } => ends(node),
        _ => Vec::new(),
    }
}

/// The first literal of `node`, with its minus, that `int` does not hold.
fn misfit_literal(node: &Node, int: Int) -> Option<(Span, What)> {
    if range(node).is_some_and(|(low, high)| int.holds(low) && int.holds(high)) {
        return None;
    }
    let bare = |node: &Node| matches!(node, Node::Lit(Literal::Int(_), _));
    if bare(node) || matches!(node, Node::Neg { operand, .. } if bare(operand)) {
        return exact(node).map(|n| (node.span(), What::Number(n)));
    }
    let mut parts = operands(node).into_iter();
    parts.find_map(|part| misfit_literal(part, int))
}

/// The first two integer types at one part of `from` and of `to` where the second does not hold the first.
fn misfit_type(from: &Ty, to: &Ty, wide: bool) -> Option<(Int, Int)> {
    if let (Some(from), Some(to)) = (from.int(), to.int()) {
        let judged = wide || to != Int::Wide;
        return (judged && to.join(from) != Some(to)).then_some((from, to));
    }
    let (from, to) = match (from, to) {
        (Ty::Is(TypeAnn::Tuple { elements }), Ty::Is(TypeAnn::Tuple { elements: places })) => {
            (elements, places)
        }
        (
            Ty::Is(TypeAnn::Generic { name, args }),
            Ty::Is(TypeAnn::Generic {
                name: other,
                args: places,
            }),
        ) if name == other && from.is_sum() => (args, places),
        _ => return None,
    };
    let mut parts = from.iter().zip(to);
    parts.find_map(|(from, to)| misfit_type(&Ty::of(from), &Ty::of(to), wide))
}

/// Is each payload of the sum `ty` a value without parts?
fn is_plain(ty: &Ty) -> bool {
    let whole = |of: &TypeAnn| !matches!(of, TypeAnn::Tuple { .. } | TypeAnn::Generic { .. });
    matches!(ty, Ty::Is(TypeAnn::Generic { args, .. }) if ty.is_sum() && args.iter().all(whole))
}

/// The parts of the type `ty` of a tuple.
fn parts_of(ty: &Ty) -> &[TypeAnn] {
    match ty {
        Ty::Is(TypeAnn::Tuple { elements }) => elements,
        _ => &[],
    }
}

impl Typer<'_> {
    /// The type of the value whose bits a calculation of the type of a literal has: `a | 1` with a `u8`
    /// asks for no width. `None`: literals alone, and `Ty::No`: a value that no declaration types.
    fn carried(&mut self, node: &Node) -> Option<Ty> {
        let parts = operands(node);
        if range(node).is_some() || matches!(node, Node::Lit(Literal::Int(_), _)) {
            return None;
        }
        match parts.is_empty() {
            // It is typed already: a copy gives the type once more.
            true => Some(self.expr(&mut node.clone())),
            false => parts.into_iter().find_map(|part| self.carried(part)),
        }
    }

    /// Why the value `node` of the type `ty` does not fit into a place of the type `int`, and where.
    /// `one_way`: `ty` is the type of several values, and `node` is one of them.
    pub(super) fn misfit(
        &mut self,
        node: &Node,
        ty: &Ty,
        int: Int,
        one_way: bool,
    ) -> Option<(Span, What)> {
        if int == Int::U64 && ty.int() == Some(Int::Wide) && is_length(node) {
            return None;
        }
        // A number that the place makes an `i64` counts as one.
        let is_type = matches!(ty.int(), Some(Int::Wide));
        if let Some((low, high)) = range(node).filter(|_| !is_type) {
            let n = if int.holds(high) { low } else { high };
            let whole = || (node.span(), What::Number(n));
            return (!int.holds(n)).then(|| misfit_literal(node, int).unwrap_or_else(whole));
        }
        let what = if *ty == Ty::Lit {
            let literal = misfit_literal(node, int);
            if literal.is_some() {
                return literal;
            }
            match self.carried(node).map(|ty| ty.int()) {
                None => What::Type(name_of(Int::Wide)),
                Some(Some(from)) if int.join(from) != Some(int) => What::Type(name_of(from)),
                _ => return None,
            }
        } else {
            let from = ty.int().filter(|_| !one_way)?;
            (int.join(from) != Some(int)).then(|| What::Type(name_of(from)))?
        };
        Some((node.span(), what))
    }

    /// [`Self::misfit`] of a number on one way of `node`, when the type `ty` of them all fits.
    pub(super) fn misfit_way(&mut self, node: &Node, ty: &Ty, int: Int) -> Option<(Span, What)> {
        let mut ways = ends(node).into_iter();
        ways.find_map(|end| self.misfit(end, ty, int, true))
    }

    /// `value` of the type `ty` goes into a place of the type `place`. Is a part of it refused?
    pub(super) fn unheld_into(&mut self, value: &Node, ty: &Ty, place: &Ty, how: &How) -> bool {
        if !self.mixed.unheld.asked() || self.engine != Engine::Lowering {
            return false;
        }
        // The payload of one end has a type of its own (`ways`).
        let own = self.mixed.unheld.ways.payload(value).cloned();
        if let Some(own) =
            own.filter(|own| how.origin == Origin::Payload && (own != ty || *own == Ty::No))
        {
            let int = place.int().filter(|int| *int != Int::Wide);
            if let (Ty::No, Some(int)) = (&own, int) {
                self.refuse_unheld((value.span(), What::Unknown), int, how);
                return true;
            }
            let alone = How {
                one_way: false,
                ..how.clone()
            };
            return self.unheld_end(value, &own, place, &alone);
        }
        self.unheld_end(value, ty, place, how)
    }

    fn unheld_end(&mut self, value: &Node, ty: &Ty, place: &Ty, how: &How) -> bool {
        let one_way = How {
            one_way: true,
            ..how.clone()
        };
        let mut found = false;
        match value {
            Node::Paren(inner, _) => return self.unheld_into(inner, ty, place, how),
            Node::Tuple { elements, .. } if elements.len() == parts_of(place).len() => {
                let how = &How {
                    part: true,
                    ..how.clone()
                };
                for (at, part) in elements.iter().enumerate() {
                    let own = parts_of(ty).get(at).map_or(Ty::No, Ty::of);
                    found |= self.unheld_into(part, &own, &Ty::of(&parts_of(place)[at]), how);
                }
                return found;
            }
            Node::Call { callee, args, .. } if place.is_sum() && args.len() == 1 => {
                if let Some(at) = payload_of(callee) {
                    let place = payload(place, at);
                    let how = How {
                        form: Form::Payload,
                        part: how.part || place.is_sum(),
                        ..how.clone()
                    };
                    return self.unheld_into(&args[0], &payload(ty, at), &place, &how);
                }
            }
            Node::ArrayLit { elements, .. } => {
                let (own, place) = (element(ty.clone()), element(place.clone()));
                for part in elements {
                    found |= self.unheld_into(part, &own, &place, &one_way);
                }
                return found;
            }
            Node::Block { .. } | Node::If { .. } | Node::Match { .. } => {
                for end in ends(value) {
                    found |= self.unheld_into(end, ty, place, &one_way);
                }
                if found {
                    return true;
                }
            }
            _ => {}
        }
        let misfit = match place.int() {
            Some(Int::Wide) if !how.wide => None,
            Some(int) => self.misfit(value, ty, int, how.one_way).map(|at| (at, int)),
            None if how.one_way => None,
            None => misfit_type(ty, place, how.wide)
                .map(|(from, to)| ((value.span(), What::Type(name_of(from))), to)),
        };
        if let Some((at, int)) = misfit {
            let how = How {
                part: how.part || place.int().is_none() && !(is_plain(ty) && is_plain(place)),
                ..how.clone()
            };
            self.refuse_unheld(at, int, &how);
            found = true;
        }
        found
    }
}
