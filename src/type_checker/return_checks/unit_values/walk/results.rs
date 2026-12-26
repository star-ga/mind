// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a call of a function gives, by the ways through its body.

use super::loops::tries;
use super::{End, Facts, Walk};
use crate::ast::{FnDefData, Node, Param, TypeAnn};

impl<'a, 'f> Walk<'a, 'f> {
    /// Does a call of a function or a closure with this result type give no value? One that is
    /// declared unit and gives a value on each way is read as that value, as before. One without
    /// a result type gives none when no way of it does.
    pub(in super::super) fn gives_none(
        facts: &'f Facts<'a>,
        result: Option<&TypeAnn>,
        params: &'a [Param],
        body: &'a [Node],
    ) -> bool {
        if result.is_some_and(|ann| facts.has_value(ann)) {
            return false;
        }
        let mut walk = Walk::new(facts);
        let end = walk.body(params, None, body);
        let (value, bare, unit) = walk.returns;
        if result.is_some() {
            return end == End::Unit || bare || unit || end == End::Never && !value;
        }
        !value && !walk.one_way && (end == End::Unit || end == End::Never && bare)
    }

    /// Does no path of `def` come back to its caller? A `return` and a `?` come back.
    pub(in super::super) fn never_returns(facts: &'f Facts<'a>, def: &'a FnDefData) -> bool {
        let mut walk = Walk::new(facts);
        let end = walk.body(&def.params, def.ret_type.as_ref(), &def.body);
        end == End::Never && walk.returns == (false, false, false) && !def.body.iter().any(tries)
    }

    /// Does `def`, which has no result type, give a value on one of its ways?
    pub(in super::super) fn gives_value(facts: &'f Facts<'a>, def: &'a FnDefData) -> bool {
        let mut walk = Walk::new(facts);
        let end = walk.body(&def.params, None, &def.body);
        end == End::Value || walk.returns.0 || walk.one_way
    }

    /// Does `def`, which has no result type, give a value on one way and none on another one?
    pub(in super::super) fn gives_on_some_way(facts: &'f Facts<'a>, def: &'a FnDefData) -> bool {
        let mut walk = Walk::new(facts);
        let end = walk.body(&def.params, None, &def.body);
        def.ret_type.is_none() && end == End::Unit && (walk.returns.0 || walk.one_way)
    }
}
