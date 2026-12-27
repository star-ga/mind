// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The body of a function, typed until no later value gives a name another type.

use super::ty::{Int, Ty};
use super::{Origin, Read, Typer, rebind};
use crate::ast::{FnDefData, Node};

impl Typer<'_> {
    pub(super) fn function(&mut self, fd: &mut FnDefData) {
        // An assignment may show that a literal binding is a `u64`: then type the body again.
        self.unsigned.clear();
        self.mixed.marks.start(&fd.body);
        self.plain.clear();
        self.widened.clear();
        self.no_store = rebind::open_end(&fd.body);
        self.asked.clear();
        self.result = fd.ret_type.as_ref().map(|ty| self.decls.resolve(ty));
        let result = self.start_function();
        loop {
            let mut body = fd.body.clone();
            let known = self.variants.pass();
            self.mixed.unheld.pass();
            let mark = self.order.len();
            for param in &fd.params {
                let ty = Ty::Is(self.decls.resolve(&param.ty));
                let half = matches!(ty.int(), Some(Int::Half(_)));
                self.bind(&param.name, ty, true);
                self.mark(&param.name, |bound| {
                    (bound.half, bound.single) = (half, true)
                });
            }
            let ty = self.stmts(&mut body, Read::Caller, result.as_ref());
            if let Some(last) = body.last_mut() {
                self.store_result(last, &ty);
            }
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

    /// `for var in start..end`: the counter has the type of its bounds.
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
        let ty = self.bounds(start, end);
        self.count_wide(start);
        self.loop_body(var, ty, body, None, Some(Origin::Counter))
    }
}
