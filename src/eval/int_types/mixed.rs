// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A comparison of a `u64` and a signed 64-bit integer answers for the two numbers.
//!
//! Both have 64 bits and no type holds both: compared as unsigned, `-1` is the largest number.
//! Here a signed side below 0 is the smaller one, and it equals no `u64`; any other one compares as
//! unsigned. A written `-1` is decided at once. The type check warns of `u < 0`, which is false for
//! every `u64`, and refuses `u == -1` and a pattern `-1` (`low_numbers`). Two unsigned sides and two
//! signed sides stay as they are, so `u == -1 as u64` finds that mark.

pub(super) mod asked;
pub(super) mod counted;
pub(super) mod first_sign;
pub(super) mod held;
mod later_width;
pub(super) mod low_numbers;
pub(super) mod next_types;
mod one_type;
mod searches;
pub(super) mod unheld;
pub(super) mod unsigned_reads;
mod ways;

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use super::cut_numbers::{Constants, CutNumber};
use super::ty::{Int, Ty};
use super::{Engine, LowRead, Typer, lowering};
use crate::ast::{BinOp, Literal, LogicalOp, MatchArm, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::callees;
use crate::eval::declared_width::NarrowScalar;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::nerve_walk::any;

#[derive(Default)]
pub(super) struct State {
    /// The number of rewritten comparisons: it keeps their names apart.
    pub(super) names: usize,
    /// The places that ask whether an unsigned value is below 0 (`true`), or whether it is not,
    /// with its type.
    below_zero: BTreeMap<(usize, usize), (bool, String)>,
    /// The numbers below 0 beside an unsigned value.
    low: low_numbers::Low,
    /// The names with a written first value below 0.
    pub(super) marks: first_sign::Marks,
    /// For `cut_numbers`: the constants that it reads, and the places that it finds.
    pub(super) constants: Option<Constants>,
    pub(super) cut: BTreeMap<(usize, usize), CutNumber>,
    /// The method calls whose result has 32 bits in the back end (`calls::half_result`).
    pub(super) half_methods: HashSet<Span>,
    /// The numbers that a type which no program wrote does not hold.
    pub(super) unheld: unheld::Places,
    /// The payloads of a sum, by its `let`, that get a written number below 0 (`later_width`).
    pub(super) low_payloads: HashSet<(Span, usize)>,
    /// The same for a signed value, or for one that nothing types.
    pub(super) signed_payloads: HashSet<(Span, usize)>,
    /// The places that read the name of a literal of constants (`places::fixed_copy`), its length.
    pub(super) fixed: HashMap<Span, Option<usize>>,
    /// The copies of a name that holds its own list for a fixed array, each with the written type.
    pub(super) copies: HashMap<Span, TypeAnn>,
    /// The name that is typed next is only read, or changed in place, by the code around it.
    pub(super) lent: Option<Span>,
    /// The types of the nodes, for the rules of release 0.11.
    pub(super) types: next_types::Types,
}

impl State {
    pub(super) fn reading(constants: Constants) -> Self {
        Self {
            constants: Some(constants),
            ..Self::default()
        }
    }
}

/// The sign of a written number, such as `-1` or `(0)`. Arithmetic on literals is no written
/// number: it has the type of its context.
pub(super) fn written(node: &Node) -> Option<Ordering> {
    match node {
        Node::Lit(Literal::Int(0), _) => Some(Ordering::Equal),
        // A negative word is a literal above `i64::MAX`.
        Node::Lit(Literal::Int(_), _) => Some(Ordering::Greater),
        Node::Paren(inner, _) => written(inner),
        Node::Neg { operand, .. } => written(operand).map(Ordering::reverse),
        _ => None,
    }
}

/// The operator of the same comparison with its sides exchanged.
fn mirrored(op: BinOp) -> BinOp {
    match op {
        BinOp::Lt => BinOp::Gt,
        BinOp::Gt => BinOp::Lt,
        BinOp::Le => BinOp::Ge,
        BinOp::Ge => BinOp::Le,
        other => other,
    }
}

/// Is `node` a sum, a difference or a product? One of unsigned values wraps where it was below 0.
fn wraps(node: &Node) -> bool {
    match node {
        // The typer casts a calculation to its type before the comparison is read.
        Node::Paren(inner, _) | Node::As { expr: inner, .. } => wraps(inner),
        Node::Binary { op, .. } => matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul),
        _ => false,
    }
}

/// Does `op`, read with `side` at the left, ask on which side of 0 `side` is? `other` is 0, or a
/// number below it beside a calculation.
fn asks_below(op: BinOp, side: &Node, other: &Node) -> Option<bool> {
    match (written(other)?, op) {
        (Ordering::Equal, BinOp::Lt | BinOp::Ge) => Some(op == BinOp::Lt),
        (Ordering::Less, _) if is_order(op) && wraps(side) => {
            Some(matches!(op, BinOp::Lt | BinOp::Le))
        }
        _ => None,
    }
}

fn is_order(op: BinOp) -> bool {
    matches!(op, BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge)
}

fn compares(op: BinOp) -> bool {
    is_order(op) || matches!(op, BinOp::Eq | BinOp::Ne)
}

/// The name of the unsigned type `ty`; a `usize` is a `u64` here.
fn unsigned_name(ty: &Ty) -> Option<String> {
    match ty.int()? {
        Int::U64 => Some("u64".to_string()),
        Int::Narrow(NarrowScalar::Unsigned(width)) | Int::Half(NarrowScalar::Unsigned(width)) => {
            Some(format!("u{width}"))
        }
        _ => None,
    }
}

pub(super) fn is_signed(ty: &Ty) -> bool {
    matches!(
        ty.int(),
        Some(Int::Wide | Int::Narrow(NarrowScalar::Signed(_)) | Int::Half(NarrowScalar::Signed(_)))
    )
}

impl Typer<'_> {
    /// Keep the place of a comparison that no value of its unsigned side can answer both ways.
    pub(super) fn note_below_zero(&mut self, node: &Node, l: &Ty, r: &Ty) {
        let Node::Binary {
            op, left, right, ..
        } = node
        else {
            return;
        };
        for (op, side, of, other) in [(*op, left, l, right), (mirrored(*op), right, r, left)] {
            let Some(ty) = unsigned_name(of) else {
                continue;
            };
            let at = (node.span().start(), node.span().end());
            if matches!(op, BinOp::Eq | BinOp::Ne) && self.is_low(other) {
                let read = self.low_read(other);
                (self.mixed.low).equal(node.span(), other.span(), ty, read);
            } else if let Some(below) = asks_below(op, side, other) {
                self.mixed.below_zero.insert(at, (below, ty));
            }
        }
    }

    /// Write out the comparison `node` when one side is a `u64` and the other one signed.
    pub(super) fn mixed_comparison(&mut self, node: &mut Node, l: &Ty, r: &Ty) {
        let Node::Binary {
            op,
            left,
            right,
            span,
        } = &mut *node
        else {
            return;
        };
        let unsigned = |ty: &Ty| ty.int() == Some(Int::U64);
        let signed_right = match (unsigned(l), unsigned(r)) {
            (true, false) => true,
            (false, true) => false,
            _ => return,
        };
        if self.engine == Engine::Updates || !compares(*op) {
            return;
        }
        let span = *span;
        let (other, unsigned_side, of) = match signed_right {
            true => (right, left, r),
            false => (left, right, l),
        };
        // The operator as it reads with the `u64` at the left.
        let seen = if signed_right { *op } else { mirrored(*op) };
        // The answer for a signed side below 0.
        let truth = matches!(seen, BinOp::Gt | BinOp::Ge | BinOp::Ne);
        if *of == Ty::Lit {
            // Every `u64` is at least 0 and none is below it: compare with 0.
            if written(other) == Some(Ordering::Less) {
                **other = Node::Lit(Literal::Int(0), span);
                let kept = if truth { BinOp::Ge } else { BinOp::Lt };
                *op = if signed_right { kept } else { mirrored(kept) };
                self.changed = true;
                self.show_unsigned(unsigned_side);
            }
            return;
        }
        // `u == NONE` with `const NONE = 0 - 1;` finds the largest `u64` until 0.11 refuses it.
        let bits = matches!(op, BinOp::Eq | BinOp::Ne) && self.compares_bits(other);
        if is_signed(of) && !self.high_constant(other) && !bits {
            self.compare_numbers(node, signed_right, truth);
        }
    }

    /// Is `node` a number that is known to be below 0: a written one or a constant?
    fn is_low(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_low(inner),
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_none() && self.decls.low_constant(name)
            }
            _ => written(node) == Some(Ordering::Less),
        }
    }

    /// How 0.10.8 read `node`, a number below 0, beside an unsigned value.
    fn low_read(&self, node: &Node) -> LowRead {
        match node {
            Node::Paren(inner, _) => self.low_read(inner),
            Node::Lit(Literal::Ident(name), _) => self.decls.low_read(name),
            _ => LowRead::Refused,
        }
    }

    /// Is `node` the name of a constant that is a calculated number below 0?
    fn compares_bits(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.compares_bits(inner),
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_none() && self.decls.compares_bits(name)
            }
            _ => false,
        }
    }

    /// Is `node` the name of a constant written above `i64::MAX`? Its word is its number.
    fn high_constant(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.high_constant(inner),
            Node::Lit(Literal::Ident(name), _) => {
                self.bound(name).is_none() && self.decls.high_constant(name)
            }
            _ => false,
        }
    }

    /// `a > b` with a signed `b` runs as `match a { x => match b as i64 { y => y < 0 || x > (y as
    /// u64) } }`: each side runs one time, the left one first.
    fn compare_numbers(&mut self, node: &mut Node, signed_right: bool, truth: bool) {
        let span = node.span();
        let zero = || Box::new(Node::Lit(Literal::Int(0), span));
        let Node::Binary {
            op, left, right, ..
        } = std::mem::replace(node, *zero())
        else {
            return;
        };
        self.mixed.names += 1;
        let names = [0, 1].map(|side| format!("__mind_mixed_{}_{side}", self.mixed.names));
        let name = |side: usize| Box::new(Node::Lit(Literal::Ident(names[side].clone()), span));
        let cast = |expr: Box<Node>, ty: TypeAnn| Box::new(Node::As { expr, ty, span });
        let signed = usize::from(signed_right);
        let mut sides = [name(0), name(1)];
        let unsigned = TypeAnn::Named("u64".to_string());
        sides[signed] = cast(name(signed), unsigned);
        let [first, second] = sides;
        let compared = Node::Binary {
            op,
            left: first,
            right: second,
            span,
        };
        let below = Node::Binary {
            op: if truth { BinOp::Lt } else { BinOp::Ge },
            left: name(signed),
            right: zero(),
            span,
        };
        let both = Node::Logical {
            op: if truth { LogicalOp::Or } else { LogicalOp::And },
            left: Box::new(below),
            right: Box::new(compared),
            span,
        };
        let mut scrutinees = [left, right];
        let value = std::mem::replace(&mut scrutinees[signed], zero());
        scrutinees[signed] = cast(value, TypeAnn::ScalarI64);
        let [left, right] = scrutinees;
        let [first, second] = names;
        let inner = bound(right, second, both, span);
        *node = bound(left, first, inner, span);
        self.changed = true;
    }
}

/// `match value { name => body }`.
pub(super) fn bound(value: Box<Node>, name: String, body: Node, span: Span) -> Node {
    let arm = MatchArm {
        pattern: Pattern::Ident(name),
        guard: None,
        body,
        span,
    };
    Node::Match {
        scrutinee: value,
        arms: vec![arm],
        span,
    }
}

/// Each place of `module` that asks whether an unsigned value is below 0 (`true`), or whether it
/// is not, with the type of the value.
pub(crate) fn below_zero(module: &Module) -> Vec<(Span, bool, String)> {
    let asks = |node: &Node| match node {
        Node::Binary {
            op, left, right, ..
        } => {
            asks_below(*op, left, right).is_some()
                || asks_below(mirrored(*op), right, left).is_some()
        }
        _ => false,
    };
    // Only such a module is typed here: every other one pays for this walk alone.
    if !module.items.iter().any(|item| any(item, &asks)) {
        return Vec::new();
    }
    let asked = |at: usize| any(&module.items[at], &asks);
    let places = noted(module, &asked, State::default()).below_zero;
    let places = places.into_iter();
    places
        .map(|((start, end), (below, ty))| (Span::new(start, end), below, ty))
        .collect()
}

/// What the typer notes in `module`. Only the functions of `asked` are typed, after the
/// module-level names.
pub(super) fn noted(module: &Module, asked: &dyn Fn(usize) -> bool, state: State) -> State {
    let aliases = LocalTypeAliases::new(&module.items);
    let _active = aliases.install();
    callees::install(module, &aliases);
    let table = lowering::table(module);
    let mut typer = Typer::new(&table, Engine::Lowering);
    typer.stores = super::doubt::stores(module, typer.engine);
    typer.mixed = state;
    for functions in [false, true] {
        for (at, item) in module.items.iter().enumerate() {
            let function = matches!(item, Node::FnDef(..) | Node::Block { .. });
            if functions == function && (!function || asked(at)) {
                typer.item(item);
            }
        }
    }
    typer.mixed
}
