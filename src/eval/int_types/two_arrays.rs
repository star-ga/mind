// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An operator on two arrays `[T; N]` gives for each element what it gives for two values of `T`.
//!
//! The back end holds each whole number of an array in 64 bits and applies one operation to the
//! whole array: it knows no sign, no width and no count of a shift, and it does not stop at a
//! division by 0. Where one of these matters the operator is written as a loop over the elements:
//! `{ let l = a; let r = b; let mut o = l; for i in 0..N { o[i] = l[i] / r[i]; } o }`. So is each
//! operator on the result of such a loop, whose numbers the build does not know.
//!
//! An array of literals has the type of the array beside it, else of the place, else `[i64; N]`.
//! The count of a shift has a type of its own.

use super::ty::{Int, OPEN, Ty, arith, int_of};
use super::{Engine, Typer, above_i64};
use crate::ast::{BinOp, BitOp, Literal, Node, Span, TypeAnn};

/// The start of the names of such a loop.
pub(crate) const NAMES: &str = "__mind_array_";

/// Does the back end give the wrong number for `node` on two arrays with elements of `bits` bits?
fn by_element(node: &Node, bits: u32) -> bool {
    match node {
        Node::Binary { op, .. } => match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul => bits < 64,
            BinOp::Div | BinOp::Mod => true,
            _ => false,
        },
        _ => shifts(node),
    }
}

fn shifts(node: &Node) -> bool {
    matches!(node, Node::Bitwise { op, .. } if matches!(op, BitOp::Shl | BitOp::Shr))
}

/// Has the value of `node` the type of its sides?
pub(super) fn calculates(node: &Node) -> bool {
    use BinOp as B;
    match node {
        Node::Binary { op, .. } => matches!(op, B::Add | B::Sub | B::Mul | B::Div | B::Mod),
        node => matches!(node, Node::Bitwise { .. }),
    }
}

pub(super) fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => bare(inner),
        node => node,
    }
}

/// The two operands of `node`.
pub(super) fn operands(node: &mut Node) -> Option<[&mut Node; 2]> {
    match node {
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            Some([&mut **left, &mut **right])
        }
        _ => None,
    }
}

fn is_list(ty: &Ty) -> bool {
    match ty {
        Ty::Is(TypeAnn::Array { .. }) => true,
        Ty::Is(TypeAnn::Generic { name, .. }) => name == "array",
        _ => false,
    }
}

/// An array whose elements have a type and its length, `None` for one of literals.
type Fixed = (Option<TypeAnn>, u32);

fn array(of: TypeAnn, length: u32) -> TypeAnn {
    let element = Box::new(of);
    TypeAnn::Array { element, length }
}

/// The type of `a & b` below a shift: an array of literals has the one of the array beside it.
pub(super) fn joined(left: Ty, right: Ty) -> Ty {
    match (&left, &right) {
        (Ty::Is(TypeAnn::Generic { name, .. }), Ty::Is(TypeAnn::Array { .. }))
            if name == "array" =>
        {
            right
        }
        _ => arith(left, right),
    }
}

impl Typer<'_> {
    /// Type an operand. An operator on literals leaves its type to the operator around it.
    pub(super) fn operand(&mut self, node: &mut Node) -> Ty {
        #[cfg(test)]
        tests::TYPED.with(|typed| typed.set(typed.get() + 1));
        self.part = calculates(bare(node));
        self.lend(node);
        self.expr(node)
    }

    /// Keep the types of the two operands for [`Self::operator`]: no operand is typed again there.
    pub(super) fn note_sides(&mut self, left: &Ty, right: &Ty) {
        let list = is_list(left) || is_list(right);
        self.sides = list.then(|| [left.clone(), right.clone()]);
    }

    pub(super) fn operator(&mut self, node: &mut Node, want: Option<&TypeAnn>) -> Ty {
        let part = std::mem::take(&mut self.part);
        self.held_beside(node);
        let ty = match node {
            Node::Binary { .. } => self.binary(node),
            _ => self.bitwise(node),
        };
        let sides = self.sides.take().filter(|_| calculates(node));
        let (Engine::Lowering, Some(types)) = (self.engine, sides) else {
            return ty;
        };
        let Some([left, right]) = operands(node) else {
            return ty;
        };
        let (Some(l), Some(r)) = (self.fixed(left, &types[0]), self.fixed(right, &types[1])) else {
            return ty;
        };
        let looped = self.is_loop(left) || self.is_loop(right);
        let (shift, length, literals) = (shifts(node), l.1, l.0.is_none() && r.0.is_none());
        let open = [l.0.is_none(), r.0.is_none()];
        let beside = r.0.clone().filter(|_| !shift);
        let place = || match want {
            Some(TypeAnn::Array { element, .. }) => Some(self.decls.resolve(element)),
            _ => None,
        };
        let of = match l.0.or(beside).or_else(place) {
            Some(of) => of,
            None if part => return Ty::Is(array(Ty::Lit.ann(), length)),
            None if high(node) => TypeAnn::Named("u64".to_string()),
            None => TypeAnn::ScalarI64,
        };
        let of_right = r.0.unwrap_or_else(|| of.clone());
        let Some(int) = int_of(&of).filter(|_| length == r.1 && (shift || of_right == of)) else {
            // Two integer types: the back end calculates in 64 bits, and nothing cuts the result.
            let both = int_of(&of).zip(int_of(&of_right));
            let Some((left_int, _)) = both.filter(|_| length == r.1) else {
                return ty;
            };
            let whole = array(TypeAnn::ScalarI64, length);
            if looped {
                *node = self.loop_over(node, [whole.clone(), whole.clone()], open);
                self.changed = true;
            }
            return Ty::Is(match left_int {
                Int::U64 => array(of, length),
                _ => whole,
            });
        };
        let whole = array(of, length);
        if looped || by_element(node, int.bits()) {
            *node = self.loop_over(node, [whole.clone(), array(of_right, length)], open);
            self.changed = true;
        } else if literals {
            return ty;
        }
        Ty::Is(whole)
    }

    /// Is `node` such a loop, or a name that holds its result? The back end applies one operation to
    /// a whole array only where it knows both arrays while it builds.
    pub(super) fn is_loop(&self, node: &Node) -> bool {
        match bare(node) {
            Node::Block { stmts, .. } => matches!(stmts.last(),
                Some(Node::Lit(Literal::Ident(name), _)) if name.starts_with(NAMES)),
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|of| of.looped),
            _ => false,
        }
    }

    /// `let name = value;` where `name` is the base of a compound assignment (`parser::compound`)
    /// and a fixed array: a store in it is one in its place, so each read of the name is `value`.
    pub(super) fn fixed_base(&mut self, name: &str, value: &mut Node, ty: &Ty) -> bool {
        let fixed = matches!(ty, Ty::Is(TypeAnn::Array { .. }));
        if !fixed || !crate::parser::is_part_name(name) {
            return false;
        }
        let place = std::mem::replace(value, zero(value.span()));
        self.bases.insert(name.to_string(), place);
        self.changed = true;
        true
    }

    /// Write the place of such a name.
    pub(super) fn base_place(&mut self, node: &mut Node) {
        let place = match &*node {
            Node::Lit(Literal::Ident(name), _) if !self.bases.is_empty() => self.bases.get(name),
            _ => None,
        };
        if let Some(place) = place.cloned() {
            *node = place;
            self.changed = true;
        }
    }

    /// The array that `node`, of the type `ty`, is: `None` for one that has no length here.
    fn fixed(&self, node: &Node, ty: &Ty) -> Option<Fixed> {
        let (of, length) = match ty {
            Ty::Is(TypeAnn::Array { element, length }) => (&**element, *length),
            Ty::Is(TypeAnn::Generic { name, args }) if name == "array" => {
                (args.first()?, u32::try_from(self.table(node)?).ok()?)
            }
            _ => return None,
        };
        let open = matches!(of, TypeAnn::Named(name) if name == OPEN);
        Some(((!open).then(|| self.decls.resolve(of)), length))
    }

    /// The length of an array of literals, also behind a name.
    pub(super) fn table(&self, node: &Node) -> Option<usize> {
        match bare(node) {
            Node::ArrayLit { elements, .. } => Some(elements.len()),
            Node::Lit(Literal::Ident(name), _) => self.bound(name)?.table,
            Node::Bitwise { left, right, .. } => self.table(left).or_else(|| self.table(right)),
            _ => None,
        }
    }

    /// `node`, whose operands go into places of `types`, as a loop. An operand that is `open` is
    /// typed at its place.
    fn loop_over(&mut self, node: &mut Node, types: [TypeAnn; 2], open: [bool; 2]) -> Node {
        let span = node.span();
        self.mixed.names += 1;
        let number = self.mixed.names;
        let [left, right, out, at] =
            ["left", "right", "out", "at"].map(|part| format!("{NAMES}{number}_{part}"));
        let read = |name: &str| Node::Lit(Literal::Ident(name.to_string()), span);
        let element = |name: &str| Node::IndexAccess {
            receiver: Box::new(read(name)),
            index: Box::new(read(&at)),
            span,
        };
        let bind = |name: &str, mutable: bool, ty: &TypeAnn, value: Node| Node::Let {
            name: name.to_string(),
            mutable,
            ann: Some(ty.clone()),
            value: Box::new(value),
            span,
        };
        let mark = self.order.len();
        let mut each = std::mem::replace(node, zero(span));
        let mut whole = Vec::new();
        for (i, side) in operands(&mut each).into_iter().flatten().enumerate() {
            let name = [&left, &right][i];
            let value = std::mem::replace(side, element(name));
            let mut made = bind(name, false, &types[i], value);
            if open[i] {
                self.let_stmt(&mut made);
            } else {
                self.bind(name, Ty::Is(types[i].clone()), true);
            }
            whole.push(made);
        }
        whole.push(bind(&out, true, &types[0], read(&left)));
        self.bind(&out, Ty::Is(types[0].clone()), true);
        let into = Node::IndexAssign {
            receiver: Box::new(read(&out)),
            index: Box::new(read(&at)),
            value: Box::new(each),
            span,
        };
        let mut turns = for_each_index(at.clone(), &types[0], into);
        self.expr(&mut turns);
        self.close(mark);
        whole.push(turns);
        whole.push(read(&out));
        Node::Block { stmts: whole, span }
    }
}

/// Has the array of literals `node` a number that is above `i64::MAX`?
fn high(node: &Node) -> bool {
    match bare(node) {
        Node::ArrayLit { elements, .. } => elements.iter().any(above_i64),
        Node::Binary { left, right, .. } => high(left) || high(right),
        Node::Bitwise { left, right, .. } => high(left) || !shifts(node) && high(right),
        _ => false,
    }
}

/// `for at in 0..N { body }` for the array type `ty`.
fn for_each_index(at: String, ty: &TypeAnn, body: Node) -> Node {
    let span = body.span();
    let length = match ty {
        TypeAnn::Array { length, .. } => i64::from(*length),
        _ => 0,
    };
    Node::For {
        var: at,
        start: Box::new(zero(span)),
        end: Box::new(Node::Lit(Literal::Int(length), span)),
        inclusive: false,
        body: vec![body],
        attrs: Vec::new(),
        span,
    }
}

fn zero(span: Span) -> Node {
    Node::Lit(Literal::Int(0), span)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    thread_local!(pub(super) static TYPED: Cell<usize> = const { Cell::new(0) });

    /// How often an operand is typed for a chain of `operators`.
    fn work(operators: usize) -> usize {
        let chain = " / b)".repeat(operators);
        let source = format!(
            "fn main() -> i64 {{ let a: [i64; 2] = [9, 8]; let b: [i64; 2] = [1, 1]; let n = 1 << 2; \
             let c = {}a{chain}; return c[0]; }}",
            "(".repeat(operators)
        );
        TYPED.with(|typed| typed.set(0));
        super::super::source_notes(&source, None);
        TYPED.with(Cell::get)
    }

    #[test]
    fn a_longer_chain_is_typed_once() {
        let (short, long) = (work(6), work(18));
        assert!(short >= 12, "the chain was not typed: {short}");
        assert!(long <= 3 * short, "{short} for 6 operators, {long} for 18");
    }
}
