// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The body of a function, typed until no later value gives a name another type.

use super::float_words::float_words;
use super::patterns::starts_low;
use super::ty::{Int, Ty, held};
use super::{Origin, Read, Typer, rebind};
use crate::ast::{FnDefData, Node, TypeAnn};

/// The type of the counter of a loop over a range of the type `ty`: an `i64`, as each number that
/// the program gives no type. It holds each value of the range, but for a range that starts at a
/// `u64` which is no low written number: that one can go above the largest `i64`.
fn counter(start: &Node, ty: Ty) -> Ty {
    match ty.int() {
        Some(Int::U64) if !starts_low(start) => ty,
        Some(_) => Ty::Is(TypeAnn::ScalarI64),
        None => ty,
    }
}

impl Typer<'_> {
    pub(super) fn function(&mut self, fd: &mut FnDefData) {
        // An assignment may show that a literal binding is a `u64`: then type the body again.
        self.unsigned.clear();
        self.mixed.marks.start(&fd.body);
        self.float.held.start();
        self.plain.clear();
        self.widened.clear();
        self.mixed.low_payloads.clear();
        self.mixed.signed_payloads.clear();
        self.no_store = rebind::open_end(&fd.body);
        self.asked.clear();
        self.float_words = float_words(fd).into_iter().map(Node::span).collect();
        self.result = fd.ret_type.as_ref().map(|ty| self.decls.resolve(ty));
        let result = self.start_function();
        loop {
            let mut body = fd.body.clone();
            let known = self.variants.pass();
            self.mixed.unheld.pass();
            self.mixed.types.pass += 1;
            let mark = self.order.len();
            for param in &fd.params {
                let ty = held(self.decls.resolve(&param.ty));
                let half = matches!(ty.int(), Some(Int::Half(_)));
                self.bind(&param.name, ty, true);
                self.mark(&param.name, |bound| {
                    (bound.half, bound.single) = (half, true)
                });
            }
            if let Some(last) = body.last() {
                let place = self.result.clone();
                self.whole_typed(last, place.as_ref());
            }
            let ty = self.stmts(&mut body, Read::Caller, result.as_ref());
            self.last_value(&mut body, &ty);
            self.close(mark);
            let again = std::mem::take(&mut self.again) || !self.variants.settled(known);
            self.found.retain(|of| !self.mixed.marks.signed(of));
            if !again && self.found.is_subset(&self.unsigned) {
                self.found.clear();
                self.mixed.unheld.keep();
                self.report_refused();
                self.end_body(&mut body);
                fd.body = body;
                return;
            }
            self.unsigned.extend(self.found.drain());
        }
    }

    /// `for var in start..end`. No program wrote the type of a `u64` counter.
    pub(super) fn for_range(&mut self, node: &mut Node) -> Ty {
        let Node::For {
            var,
            start,
            end,
            body,
            ..
        } = node
        else {
            return Ty::No;
        };
        self.whole_count(start);
        self.whole_count(end);
        let ty = self.bounds(start, end);
        let ty = counter(start, ty);
        self.count_wide(start);
        let unwritten = (ty.int() == Some(Int::U64)).then_some(Origin::Counter);
        self.loop_body(var, ty, body, None, unwritten)
    }
}
