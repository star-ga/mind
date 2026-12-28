// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The comparison of the two typings of a module: a calculation whose type in release 0.11 does not
//! hold each number that it gives now has another value then. The numbers come from the literals, the
//! masks and the types of the parts, so `(a & 15) + 48` of a `u8` changes nothing.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::super::held::{exact, range};
use super::super::unheld::name_of;
use super::{NextValue, Types, place};
use crate::ast::{BinOp, BitOp, Literal, Module, Node, Span};
use crate::eval::int_types::ty::{Int, Ty, arith};
use crate::type_checker::nerve_walk::{any, for_each_child};

/// The smallest and the largest number.
type Range = (i128, i128);

fn limits(int: Int) -> Range {
    let signed = int.holds(-1);
    let top = 1i128 << (int.bits() - u32::from(signed));
    (if signed { -top } else { 0 }, top - 1)
}

fn within((low, high): Range, int: Int) -> bool {
    int.holds(low) && int.holds(high)
}

/// The operands of a calculation that give its value their bits.
fn operands(node: &Node) -> Vec<&Node> {
    match node {
        Node::Binary {
            op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
            left,
            right,
            ..
        } => vec![&**left, &**right],
        Node::Bitwise {
            op: BitOp::Shl,
            left,
            ..
        } => vec![&**left],
        Node::Neg { operand, .. } | Node::BitNot { operand, .. } => vec![&**operand],
        _ => Vec::new(),
    }
}

/// The place of the calculation `node`, with the parentheses around its first operand.
fn whole(node: &Node) -> Span {
    match node {
        Node::Binary { left, right, .. } | Node::Bitwise { left, right, .. } => {
            Span::new(left.span().start(), right.span().end())
        }
        _ => node.span(),
    }
}

/// The two typings of a module.
struct Both {
    now: Types,
    then: Types,
    found: Vec<NextValue>,
    /// The names that some statement assigns.
    assigned: BTreeSet<String>,
    /// The first values of the variables without a written type, the last one of each name.
    first: BTreeMap<String, Span>,
    /// The variable whose assignment is read.
    target: Option<String>,
    /// The place around the node that is read has fewer than 64 bits.
    small: bool,
}

impl Both {
    /// The type of `node` in release 0.11, where it is another one than now.
    fn changed(&self, node: &Node) -> Option<Int> {
        let then = self.then.int(node);
        (self.now.int(node) != then).then(|| then.unwrap_or(Int::Wide))
    }

    /// The numbers that `node` can give: by its literals, by a mask, and by the types of its parts.
    fn range(&self, node: &Node) -> Option<Range> {
        let of_type = self.then.int(node).map(limits);
        let written = range(node).or_else(|| match node {
            Node::Paren(inner, _) => self.range(inner),
            Node::Bitwise {
                op: BitOp::And,
                left,
                right,
                ..
            } => {
                let masks = [left, right].into_iter().filter_map(|side| exact(side));
                masks.filter(|n| *n >= 0).min().map(|n| (0, n))
            }
            Node::Bitwise {
                op: BitOp::Shr,
                left,
                right,
                ..
            } => {
                let count = exact(right).filter(|n| (0..64).contains(n))?;
                self.range(left).map(|(a, b)| (a >> count, b >> count))
            }
            _ => self.result(node),
        });
        match (written, of_type) {
            (Some(all), Some((low, high))) if low <= all.0 && all.1 <= high => Some(all),
            (written, None) => written,
            (_, of_type) => of_type,
        }
    }

    /// The numbers that the calculation `node` gives when no type cuts one.
    fn result(&self, node: &Node) -> Option<Range> {
        let parts = operands(node).into_iter().map(|part| self.range(part));
        let parts = parts.collect::<Option<Vec<_>>>()?;
        let (&(a, b), other) = (parts.first()?, parts.get(1));
        let (c, d) = other.copied().unwrap_or((0, 0));
        match node {
            Node::Binary { op: BinOp::Add, .. } => Some((a + c, b + d)),
            Node::Binary { op: BinOp::Sub, .. } => Some((a - d, b - c)),
            Node::Binary { op: BinOp::Mul, .. } => {
                let all = [a, b].map(|x| [c, d].map(|y| x.checked_mul(y)));
                let all = all.concat().into_iter().collect::<Option<Vec<_>>>()?;
                Some((*all.iter().min()?, *all.iter().max()?))
            }
            Node::Bitwise { right, .. } => {
                let count = exact(right).filter(|n| (0..32).contains(n))?;
                Some((a << count, b << count))
            }
            Node::Neg { .. } => Some((-b, -a)),
            Node::BitNot { .. } => Some((!b, !a)),
            _ => None,
        }
    }

    /// Can the calculation `node`, which has the type `then` in release 0.11, have another value?
    fn differs(&self, node: &Node, then: Int) -> bool {
        let cut_now = self.now.int(node).is_some();
        // A number that the type beside it does not hold is refused then.
        let parts = operands(node);
        let refused = parts.iter().zip(parts.iter().rev()).any(|(side, beside)| {
            let number = exact(side).zip(self.changed(beside));
            number.is_some_and(|(n, int)| !int.holds(n))
        });
        let fits = |range: Option<Range>| range.is_some_and(|range| within(range, then));
        match node {
            Node::Binary { op: BinOp::Mod, .. } => refused,
            // One quotient alone has more bits than its operands: the smallest number by -1.
            Node::Binary {
                op: BinOp::Div,
                left,
                right,
                ..
            } => {
                let smallest = self.range(left).is_none_or(|(low, _)| !then.holds(-low));
                let minus_one = self.range(right).is_none_or(|(a, b)| a <= -1 && -1 <= b);
                refused || cut_now || then.holds(-1) && smallest && minus_one
            }
            _ => cut_now || !fits(self.result(node)),
        }
    }

    /// Does the calculation `node` have one type in both releases when the operand at `at` is a
    /// variable of the type `int`?
    fn fixed_by_a_name(&self, node: &Node, at: usize, int: Int) -> bool {
        let parts = operands(node);
        if matches!(node, Node::Bitwise { .. }) {
            return true;
        }
        let Some(other) = parts.get(1 - at) else {
            return false;
        };
        let name = self.then.of(parts[at]);
        let with = |other: Ty| match at {
            0 => arith(name.clone(), other).int(),
            _ => arith(other, name.clone()).int(),
        };
        exact(other).is_none_or(|n| int.holds(n))
            && with(self.now.of(other)) == with(self.then.of(other))
    }

    /// The variable that has to say its type, and whether it is `operand` itself.
    fn variable(&self, operand: &Node) -> (Option<(String, Span)>, bool) {
        let of = |name: &String| Some((name.clone(), *self.first.get(name)?));
        let mut bare = operand;
        while let Node::Paren(inner, _) = bare {
            bare = inner;
        }
        match bare {
            Node::Lit(Literal::Ident(name), _) if self.assigned.contains(name) => (of(name), true),
            _ => (self.target.as_ref().and_then(of), false),
        }
    }

    /// Note the calculations of `node`. `bits`: only the low ones of its value are read, for its
    /// place or a mask cuts the rest. Is `node` such a calculation, or an operand of it?
    fn walk(&mut self, node: &Node, bits: Option<u32>) -> bool {
        let Some((of_place, cast)) = self.now.places.get(&place(node)).copied() else {
            return self.calculation(node, bits);
        };
        let small = !cast && of_place < u64::BITS;
        let outer = std::mem::replace(&mut self.small, small);
        let noted = self.calculation(node, Some(of_place));
        self.small = outer;
        noted
    }

    fn calculation(&mut self, node: &Node, bits: Option<u32>) -> bool {
        match node {
            Node::Let { name, value, .. } => drop(self.first.insert(name.clone(), value.span())),
            Node::Assign { name, value, .. } => {
                let target = self.changed(node).map(|_| name.clone());
                let outer = std::mem::replace(&mut self.target, target);
                self.walk(value, None);
                self.target = outer;
                return false;
            }
            _ => {}
        }
        if let Node::Paren(inner, _) = node {
            return self.walk(inner, bits);
        }
        // The low bits of these are made of the low bits of the operands.
        let low = match node {
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                ..
            }
            | Node::Neg { .. }
            | Node::BitNot { .. } => bits,
            // The low bits of `x >> n` are higher ones of `x`.
            Node::Bitwise { op: BitOp::Shr, .. } => None,
            Node::Bitwise {
                op, left, right, ..
            } => {
                let masks = [left, right].into_iter().filter_map(|side| exact(side));
                let mask = masks.filter(|n| *op == BitOp::And && *n >= 0).min();
                mask.map(|n| i128::BITS - n.leading_zeros()).or(bits)
            }
            _ => None,
        };
        let parts = operands(node);
        let mut told = false;
        for_each_child(node, &mut |child| {
            let count = matches!(node, Node::Bitwise { op: BitOp::Shl | BitOp::Shr, right, .. }
                if std::ptr::eq(&**right, child));
            let noted = self.walk(child, low.filter(|_| !count));
            told |= noted && parts.iter().any(|part| std::ptr::eq(*part, child));
        });
        let Some(then) = self.changed(node).filter(|_| !told && !parts.is_empty()) else {
            return told;
        };
        // Bits that both types have are the same ones.
        let now = self.now.int(node).map_or(u64::BITS, Int::bits);
        let read = |bits: u32| bits > then.bits().min(now);
        if !bits.is_none_or(read) && !matches!(node, Node::Binary { op: BinOp::Div, .. })
            || !self.differs(node, then)
        {
            return false;
        }
        let of = |at: usize| parts.get(at).and_then(|part| self.changed(part));
        let Some((at, int)) = (0..parts.len()).find_map(|at| of(at).map(|int| (at, int))) else {
            return false;
        };
        let (variable, own) = self.variable(parts[at]);
        self.found.push(NextValue {
            span: whole(node),
            operand: parts[at].span(),
            ty: name_of(int),
            typed: self.fixed_by_a_name(node, at, int),
            wide: self.now.of(parts[at]) != Ty::Lit,
            variable,
            own,
            small: self.small,
        });
        true
    }
}

/// The names that some statement of `node` assigns.
fn assigned(node: &Node) -> BTreeSet<String> {
    let names = RefCell::new(BTreeSet::new());
    any(node, &|node| {
        if let Node::Assign { name, .. } = node {
            names.borrow_mut().insert(name.clone());
        }
        false
    });
    names.into_inner()
}

/// The calculations of `module` with another value by the types `then` than by the types `now`.
pub(super) fn compared(module: &Module, now: Types, then: Types) -> Vec<NextValue> {
    let mut both = Both {
        now,
        then,
        found: Vec::new(),
        assigned: BTreeSet::new(),
        first: BTreeMap::new(),
        target: None,
        small: false,
    };
    for item in &module.items {
        both.assigned = assigned(item);
        both.walk(item, None);
    }
    both.found
}
