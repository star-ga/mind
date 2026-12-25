// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of two values together, and the mark of an integer type that no `let` wrote: it stays
//! on a result until a written type is as wide as the result.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{Ty, integer, is_float};
use crate::ast::{BinOp, BitOp, TypeAnn};

impl Ty {
    /// The type that a `let` without a written type holds: an integer type, marked.
    pub(super) fn free(self) -> Ty {
        match self {
            Ty::Is(ty) if integer(&ty).is_some() => Ty::Free(ty),
            other => other,
        }
    }

    /// The same type without the mark.
    pub(super) fn unmarked(self) -> Ty {
        match self {
            Ty::Free(ty) => Ty::Is(ty),
            other => other,
        }
    }

    /// The type of the counter of a loop over these bounds: marked when no bound has a written one.
    pub(super) fn counted(self) -> Ty {
        match self {
            Ty::Int => Ty::Is(TypeAnn::ScalarI64).free(),
            other => other.fixed(),
        }
    }

    fn written_bits(&self) -> Option<u32> {
        match self {
            Ty::Is(ty) => integer(ty).map(|ty| ty.bits),
            _ => None,
        }
    }

    /// `join` of the two types, with the mark when one has it and neither wrote that width.
    fn marked(self, other: Ty, join: impl FnOnce(Ty, Ty) -> Ty) -> Ty {
        if !matches!(self, Ty::Free(_)) && !matches!(other, Ty::Free(_)) {
            return join(self, other);
        }
        let written = self.written_bits().max(other.written_bits());
        let joined = join(self.unmarked(), other.unmarked());
        match &joined {
            Ty::Is(ty) if integer(ty).is_some_and(|ty| written < Some(ty.bits)) => joined.free(),
            _ => joined,
        }
    }

    pub(super) fn merge(self, other: Ty) -> Ty {
        self.marked(other, Ty::join)
    }

    fn join(self, other: Ty) -> Ty {
        match (self, other) {
            (Ty::Never, one) | (one, Ty::Never) => one,
            (left, right) if left == right => left,
            (Ty::Int, Ty::High) | (Ty::High, Ty::Int) => Ty::High,
            (Ty::Int | Ty::High, Ty::Is(ty)) | (Ty::Is(ty), Ty::Int | Ty::High)
                if integer(&ty).is_some() =>
            {
                Ty::Is(ty)
            }
            (Ty::Float, Ty::Is(ty)) | (Ty::Is(ty), Ty::Float) if is_float(&ty) => Ty::Is(ty),
            _ => Ty::Unknown,
        }
    }

    /// The type of `self + other`, as the program runs it: the one of two integer types that
    /// holds the other. When none does, their signs differ, and it is the unsigned one of 64
    /// bits. An arithmetic result wraps at the wider one, of 8 or 16 bits at the left one of two
    /// equally wide ones. Another result has no such width: `i64` holds it.
    pub(super) fn arith(self, other: Ty, wraps: bool) -> Ty {
        self.marked(other, |left, right| left.wider(right, wraps))
    }

    fn wider(self, other: Ty, wraps: bool) -> Ty {
        if let (Ty::Is(left), Ty::Is(right)) = (&self, &other) {
            if let (Some(a), Some(b)) = (integer(left), integer(right)) {
                let left = match a.bits.max(b.bits) {
                    _ if a.holds(b) || b.holds(a) => a.holds(b),
                    64 => !a.signed,
                    bits if wraps && (a.bits != b.bits || bits < 32) => a.bits >= b.bits,
                    _ => return Ty::Is(TypeAnn::ScalarI64),
                };
                return if left { self } else { other };
            }
        }
        self.join(other)
    }

    pub(super) fn binary(self, op: &BinOp, other: Ty) -> Ty {
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                self.arith(other, true)
            }
            _ => Ty::Is(TypeAnn::ScalarBool),
        }
    }

    pub(super) fn bitwise(self, op: &BitOp, other: Ty) -> Ty {
        match op {
            BitOp::Shl | BitOp::Shr => self,
            _ => self.arith(other, false),
        }
    }
}
