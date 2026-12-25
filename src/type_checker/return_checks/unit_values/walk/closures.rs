// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The end of a closure, written or lifted to a function by the lowering.

use super::super::binds;
use super::{End, Walk};
use crate::ast::{FnDefData, Node, Param, Span, TypeAnn};

impl<'a, 'f> Walk<'a, 'f> {
    /// Is the `return` at `span` the one that the lowering put at the end of a closure?
    pub(super) fn is_lifted(&self, span: Span) -> bool {
        self.facts.lifted.contains(&(span.start(), span.end()))
    }

    /// A function of the file, or a closure that became one.
    pub(super) fn function(&mut self, def: &'a FnDefData) -> End {
        let names = std::mem::take(&mut self.names);
        self.body(&def.params, def.ret_type.as_ref(), &def.body);
        self.names = names;
        End::Value
    }

    /// A closure ends as a function does, whose end the function contract owns. One difference:
    /// a body that ends in a binding and has no `return v` leaves the lowering nothing to return.
    pub(super) fn closure(
        &mut self,
        params: &'a [Param],
        result: Option<&'a TypeAnn>,
        body: &'a [Node],
        span: Span,
    ) -> End {
        let outer = std::mem::take(&mut self.returns);
        self.body(params, result, body);
        let returns_value = std::mem::replace(&mut self.returns, outer).0;
        let needed = result.is_some_and(|ann| self.facts.has_value(ann));
        if needed && !returns_value && body.last().is_some_and(binds) {
            self.found.push(span);
        }
        End::Value
    }
}
