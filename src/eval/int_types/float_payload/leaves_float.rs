// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where a value that was made a float, or a payload, leaves the expression that holds it: a
//! `print`, a built-in sum and a float parameter.
//!
//! No build writes a float. A value that became a float from a payload is written as the integer
//! that it equals; one with a fraction stops the program with a message that says so.

use super::{Leaf, WHAT, key, single};
use crate::ast::{BinOp, Literal, Node, TypeAnn};
use crate::eval::callees;
use crate::eval::float_ops::float_binary;
use crate::eval::int_types::Typer;
use crate::eval::int_types::ty::{Int, Ty, is_float, payload};
use crate::eval::lower::assert_trap;
use crate::eval::sum_methods::prelude_variant;
use crate::eval::value::Value;
use crate::opt::fold::const_float;

/// What the program says when such a value is no integer.
const FRACTION: &str = "print writes an integer, and this float has a fraction";

/// The number that `node` writes: a literal, or a calculation of written numbers.
fn written(node: &Node) -> Option<f64> {
    if let Some(value) = const_float(node) {
        return Some(value);
    }
    match node {
        Node::Paren(inner, _) => written(inner),
        Node::Binary {
            op, left, right, ..
        } => match float_binary(*op, written(left)?, written(right)?) {
            Ok(Value::Float(value)) => Some(value),
            _ => None,
        },
        _ => None,
    }
}

impl Typer<'_> {
    /// What `node` prints or puts into a built-in sum: a name or a value that was made a float
    /// is its integer there. A float does not build as a payload, and a `u64` is no payload of a
    /// float: it would be read as a signed number.
    pub(super) fn built(&mut self, node: &mut Node, ty: &Ty, want: Option<&TypeAnn>) {
        let want = want.map(|want| payload(&Ty::Is(want.clone()), 0));
        let floats = matches!(&want, Some(Ty::Is(want)) if is_float(want));
        if floats && ty.is_sum() && payload(ty, 0).int() == Some(Int::U64) {
            self.decls.refuse(node.span(), WHAT);
        }
        let (args, sum) = match node {
            Node::Print { args, .. } => (args, false),
            Node::Call { callee, args, span }
                if ty.is_sum()
                    && prelude_variant(callee).is_some()
                    && !callees::names_fn(callee, *span) =>
            {
                (args, true)
            }
            _ => return,
        };
        for arg in args {
            let made = self.float.made.get(&key(arg)).copied();
            let converted = made.or_else(|| self.converted_name(arg));
            let leaf = self.float.leaves.get(&key(arg)).copied();
            if sum && converted == Some(true) {
                self.decls.refuse(arg.span(), WHAT);
            } else if converted.is_some() {
                self.integer_of(arg);
            } else if sum {
                let unsigned = matches!(leaf, Some(Leaf::Integer { unsigned: true }));
                if matches!(leaf, Some(Leaf::Float { .. })) || (floats && unsigned) {
                    self.decls.refuse(arg.span(), WHAT);
                }
            }
        }
    }

    /// Is a fraction written for the value of `node`, typed just now? No payload can hold it. A
    /// value that is not known is asked where it runs (`integer_of`).
    pub(super) fn has_written_fraction(&self, node: &Node) -> bool {
        let last = |list: &[Node]| list.last().is_some_and(|n| self.has_written_fraction(n));
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => {
                self.has_written_fraction(inner)
            }
            Node::As { expr, ty, .. } if is_float(ty) => self.has_written_fraction(expr),
            Node::Block { stmts, .. } => last(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => last(then_branch) || else_branch.as_deref().is_some_and(last),
            Node::Match { arms, .. } => {
                (arms.iter()).any(|arm| self.has_written_fraction(&arm.body))
            }
            node => {
                self.converted_name(node) == Some(true)
                    || written(node).is_some_and(|value| value.fract() != 0.0)
            }
        }
    }

    /// The name of a value that was made a float; `true`: a fraction is written for it.
    fn converted_name(&self, node: &Node) -> Option<bool> {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name)?.converted,
            _ => None,
        }
    }

    /// `{ let t = value; if t as f64 == t as i64 as f64 { t as i64 } else { stop } }`
    fn integer_of(&mut self, value: &mut Node) {
        let span = value.span();
        let name = format!("__float_shown_{}_{}", span.start(), span.end());
        let read = Node::Lit(Literal::Ident(name.clone()), span);
        let inner = std::mem::replace(value, read.clone());
        let mut integer = read.clone();
        self.cast(&mut integer, &TypeAnn::ScalarI64);
        let mut back = integer.clone();
        self.cast(&mut back, &TypeAnn::ScalarF64);
        let mut wide = read;
        self.cast(&mut wide, &TypeAnn::ScalarF64);
        let same = Node::Binary {
            op: BinOp::Eq,
            left: Box::new(wide),
            right: Box::new(back),
            span,
        };
        let stop = vec![
            assert_trap::trap_call(Some(FRACTION), span),
            Node::Lit(Literal::Int(0), span),
        ];
        let shown = Node::If {
            cond: Box::new(same),
            then_branch: vec![integer],
            else_branch: Some(stop),
            span,
        };
        let keep = Node::Let {
            name,
            mutable: false,
            ann: None,
            value: Box::new(inner),
            span,
        };
        *value = Node::Block {
            stmts: vec![keep, shown],
            span,
        };
    }

    /// A payload that a float parameter takes becomes a float.
    pub(crate) fn payload_arguments(&mut self, args: &mut [Node], params: &[TypeAnn]) {
        for (arg, param) in args.iter_mut().zip(params) {
            let param = self.decls.resolve(param);
            let takes = is_float(&param) && self.reads_payload(arg);
            if takes && !self.make_float(arg, single(&Ty::Is(param))) {
                self.decls.refuse(arg.span(), WHAT);
            }
        }
    }
}
