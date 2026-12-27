// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The receipts of the folded loops, and which of them the artifact can carry.

use super::*;
use crate::ir::{IRModule, Instr};

/// Each receipt with the generic function that its loop stands in.
#[derive(Default)]
pub struct Receipts(Vec<(Option<String>, CollapseReceipt)>);

impl Receipts {
    fn push(&mut self, template: Option<String>, receipt: CollapseReceipt) {
        self.0.push((template, receipt));
    }

    /// A generic function is lowered once for each list of types that a call gives (`name$i64`),
    /// so a loop of one that nobody calls is not in the body, and its receipt is not written.
    pub fn of_body(self, ir: &IRModule) -> Vec<CollapseReceipt> {
        let instance = |template: &str, name: &str| {
            let rest = name.strip_prefix(template);
            rest.is_some_and(|types| types.starts_with('$'))
        };
        let made = |template: &str| {
            let mut all = ir.instrs.iter();
            all.any(|i| matches!(i, Instr::FnDef { name, .. } if instance(template, name)))
        };
        let kept = self.0.into_iter();
        let kept = kept.filter(|(template, _)| template.as_deref().is_none_or(made));
        kept.map(|(_, receipt)| receipt).collect()
    }
}

/// The name of a generic function.
pub(super) fn template(item: &Node) -> Option<String> {
    match item {
        Node::FnDef(def, _) if !def.type_params.is_empty() => Some(def.name.clone()),
        _ => None,
    }
}

/// Record an S4 collapse receipt for an affine sum that folded to a single
/// constant. Only fires when `A`/`B`/`LO`/`HI` are ALL compile-time constants
/// (the exact case `build_closed_form` emits `acc = acc + ConstI64(closed_form)`)
/// so the recorded `constant` is byte-for-byte the literal materialised in the
/// mic@3 body. Symbolic-bound collapses (which emit a runtime expression, not a
/// constant) record nothing.
pub(super) fn record_affine_receipt(affine: &AffineSum, ctx: &mut Ctx) {
    if let (Some(a), Some(b), Some(lo), Some(hi)) = (
        eval_const_i64(&affine.a),
        eval_const_i64(&affine.b),
        eval_const_i64(&affine.lo),
        eval_const_i64(&affine.hi),
    ) {
        ctx.receipts.push(
            ctx.template.clone(),
            CollapseReceipt::AffineSum {
                a,
                b,
                lo,
                hi,
                constant: closed_form_i64(a, b, lo, hi),
            },
        );
    }
}

/// Record an S4 collapse receipt for a geometric power that folded to a single
/// factor. Only fires when `R`/`LO`/`HI` are ALL compile-time constants (the
/// exact case `build_geometric` emits `acc = acc * ConstI64(R^n)`), so the
/// recorded `constant` (the factor `R^(HI-LO)`) is byte-for-byte the literal in
/// the mic@3 body.
pub(super) fn record_geometric_receipt(geo: &GeometricPow, ctx: &mut Ctx) {
    if let (Some(r), Some(lo), Some(hi)) = (
        eval_const_i64(&geo.r),
        eval_const_i64(&geo.lo),
        eval_const_i64(&geo.hi),
    ) {
        ctx.receipts.push(
            ctx.template.clone(),
            CollapseReceipt::GeometricPow {
                r,
                lo,
                hi,
                constant: geometric_pow_i64(r, lo, hi),
            },
        );
    }
}
