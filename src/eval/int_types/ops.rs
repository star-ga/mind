// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The forms where a lost integer type changes a value: an operator, a `let`, a call.

use super::shown::Lat;
use super::ty::{Int, Ty, arith, element, int_of, payload};
use super::{Engine, Typer};
use crate::ast::{BinOp, BitOp, Literal, Node, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;

impl Typer<'_> {
    pub(super) fn let_stmt(&mut self, node: &mut Node) -> Ty {
        let Node::Let {
            name,
            ann,
            value,
            span,
            ..
        } = node
        else {
            return Ty::No;
        };
        let mut ty = self.expr(value);
        let mut open = None;
        if let Some(declared) = ann {
            let declared = self.decls.resolve(declared);
            // The signed name of an unsigned value.
            if ty.int() == Some(Int::U64) && int_of(&declared) == Some(Int::Wide) {
                self.cast(value, &declared);
            }
            ty = Ty::Is(declared);
        } else {
            if ty == Ty::Lit {
                open = Some(*span);
                if self.unsigned.contains(span) {
                    ty = Ty::Is(TypeAnn::Named("u64".to_string()));
                }
            }
            let write = match ty.int() {
                Some(Int::Narrow(_)) => true,
                Some(Int::U64) => self.engine == Engine::Evaluator || !self.reads_unsigned(value),
                _ => false,
            };
            if write {
                *ann = Some(ty.clone().ann());
                self.changed = true;
            }
            ty = ty.or_i64();
        }
        self.bind(name, ty, true);
        if let Some(bound) = self.names.get_mut(name.as_str()).and_then(|s| s.last_mut()) {
            bound.open = open;
        }
        Ty::No
    }

    pub(super) fn unary(&mut self, node: &mut Node) -> Ty {
        let (Node::Neg { operand, .. } | Node::BitNot { operand, .. }) = &mut *node else {
            return Ty::No;
        };
        let ty = self.expr(operand);
        // `~a` of a `u8` has 8 bits, and `-a` of an `i8` wraps at 8 bits.
        if let (Some(Int::Narrow(_)), Ty::Is(ann)) = (ty.int(), &ty) {
            self.cast(node, ann);
        }
        ty
    }

    pub(super) fn binary(&mut self, node: &mut Node) -> Ty {
        let Node::Binary {
            op, left, right, ..
        } = &mut *node
        else {
            return Ty::No;
        };
        let op = *op;
        let (l, r) = (self.expr(left), self.expr(right));
        let ty = arith(l.clone(), r.clone());
        let signed = !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Eq | BinOp::Ne
        );
        if signed
            && ty.int() == Some(Int::U64)
            && !self.reads_unsigned(left)
            && !self.reads_unsigned(right)
        {
            let is_left = l.int() == Some(Int::U64);
            self.show_unsigned(if is_left { &mut *left } else { &mut *right });
        }
        if !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
        ) {
            return Ty::Is(TypeAnn::ScalarBool);
        }
        let Some(int) = ty.int() else {
            return ty;
        };
        let read = Lat::join(self.lattice(left), self.lattice(right));
        if let Lat::Narrow(width) = &read
            && int != Int::Narrow(*width)
        {
            // The engine reads one narrow operand only: write the type of the other one.
            for (side, own) in [(&mut *left, &l), (&mut *right, &r)] {
                if self.lattice(side) == Lat::Neutral
                    && own.int().is_some()
                    && let Ty::Is(own) = own
                {
                    self.cast(side, own);
                }
            }
        }
        let read = Lat::join(self.lattice(left), self.lattice(right));
        if let (Int::Narrow(width), Ty::Is(ann)) = (int, &ty)
            && read != Lat::Narrow(width)
            && self
                .number(node)
                .is_none_or(|n| apply_narrow_kind(n, width) != n)
        {
            self.cast(node, ann);
        }
        ty
    }

    /// The exact number of an expression of literals and constants: one that its type holds
    /// needs no wrap.
    fn number(&self, node: &Node) -> Option<i64> {
        match node {
            Node::Lit(Literal::Int(number), _) => Some(*number),
            Node::Lit(Literal::Ident(name), _) if self.bound(name).is_none() => {
                self.decls.number(name)
            }
            Node::Paren(inner, _) => self.number(inner),
            Node::Binary {
                op, left, right, ..
            } => {
                let (left, right) = (self.number(left)?, self.number(right)?);
                match op {
                    BinOp::Add => left.checked_add(right),
                    BinOp::Sub => left.checked_sub(right),
                    BinOp::Mul => left.checked_mul(right),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    pub(super) fn bitwise(&mut self, node: &mut Node) -> Ty {
        let Node::Bitwise {
            op, left, right, ..
        } = node
        else {
            return Ty::No;
        };
        let (l, r) = (self.expr(left), self.expr(right));
        if !matches!(op, BitOp::Shl | BitOp::Shr) {
            return arith(l, r);
        }
        // The left operand alone gives the type of a shift.
        match (l.int(), &l) {
            (Some(Int::Narrow(width)), Ty::Is(ann)) if self.lattice(left) != Lat::Narrow(width) => {
                self.cast(left, ann);
            }
            (Some(Int::U64), _) if *op == BitOp::Shr && !self.reads_unsigned(left) => {
                self.show_unsigned(left);
            }
            (Some(Int::Wide | Int::Narrow(_)), _) if self.reads_unsigned(right) => {
                self.cast(right, &TypeAnn::ScalarI64);
            }
            _ => {}
        }
        l
    }

    pub(super) fn call(&mut self, node: &mut Node) -> Ty {
        let Node::Call { callee, args, span } = node else {
            return Ty::No;
        };
        let types: Vec<Ty> = args.iter_mut().map(|arg| self.expr(arg)).collect();
        if self.bound(callee).is_some() {
            return Ty::No;
        }
        let Some(found) = self.decls.callee(callee, *span) else {
            return self.decls.variant(callee, &types);
        };
        let Some(ret) = &found.ret else {
            return Ty::No;
        };
        if found.type_params.is_empty() {
            return Ty::Is(self.decls.resolve(ret));
        }
        // A generic function runs at the type of its arguments.
        for (arg, ty) in args.iter_mut().zip(&types) {
            if let (Some(Int::U64 | Int::Narrow(_)), Ty::Is(ann)) = (ty.int(), ty)
                && !matches!(arg, Node::As { .. })
            {
                self.cast(arg, ann);
            }
        }
        found.at(&types)
    }

    pub(super) fn method(&mut self, node: &mut Node) -> Ty {
        let Node::MethodCall {
            receiver,
            method,
            args,
            span,
        } = node
        else {
            return Ty::No;
        };
        let owner = self.expr(receiver);
        let types: Vec<Ty> = args.iter_mut().map(|arg| self.expr(arg)).collect();
        if matches!(owner, Ty::Is(TypeAnn::Generic { .. })) {
            return match method.as_str() {
                "unwrap" | "expect" | "unwrap_or" => payload(&owner, 0),
                "unwrap_err" => payload(&owner, 1),
                "get" => element(owner),
                "len" | "length" => Ty::Is(TypeAnn::ScalarI64),
                _ => Ty::No,
            };
        }
        let Some(name) = owner.name() else {
            return Ty::No;
        };
        let bare = name.rsplit('.').next().unwrap_or(name).to_lowercase();
        let function = format!("{bare}_{method}");
        match self.decls.method(&function) {
            Some(found) => {
                let ret = found.at(&types);
                // The lowering makes this call itself; the evaluator needs it written.
                if self.engine == Engine::Evaluator && self.decls.has_fields(name) {
                    let first =
                        std::mem::replace(&mut **receiver, Node::Lit(Literal::Int(0), *span));
                    let rest = std::mem::take(args);
                    *node = Node::Call {
                        callee: function,
                        args: std::iter::once(first).chain(rest).collect(),
                        span: *span,
                    };
                    self.changed = true;
                }
                ret
            }
            None if args.is_empty() => self.field(&owner, method),
            None => Ty::No,
        }
    }
}
