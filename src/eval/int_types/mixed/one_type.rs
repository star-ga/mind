// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Several values of one type: the elements of a list, and the arguments that stand for one type parameter.
//! One of them that is made of a counter gives the others its type.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::counted::Made;
use super::held::How;
use super::unheld::Form;
use crate::ast::{Node, TypeAnn};
use crate::eval::int_types::Typer;
use crate::eval::int_types::decls::Declared;
use crate::eval::int_types::ty::Ty;

impl Typer<'_> {
    /// The values `nodes` have one type, and `made` says which of them are made of a counter.
    pub(in crate::eval::int_types) fn unheld_beside(
        &mut self,
        nodes: &[&Node],
        types: &[Ty],
        made: &[Made],
    ) {
        for beside in 0..nodes.len() {
            let Some(origin) = made[beside].origin() else {
                continue;
            };
            let how = How::new(Form::Beside(nodes[beside].span()), origin);
            for at in (0..nodes.len()).filter(|at| *at != beside) {
                self.unheld_into(nodes[at], &types[at], &types[beside], &how);
            }
        }
    }

    /// The arguments of a generic function that stand for one type parameter have one type.
    pub(in crate::eval::int_types) fn unheld_arguments(
        &mut self,
        found: &Declared,
        args: &[Node],
        types: &[Ty],
        made: &[Made],
    ) {
        if made.iter().all(|made| made.origin().is_none()) {
            return;
        }
        for name in &found.type_params {
            let is = |at: &usize| matches!(found.params.get(*at), Some(TypeAnn::Named(of)) if of == name);
            let all: Vec<usize> = (0..args.len()).filter(is).collect();
            let nodes: Vec<&Node> = all.iter().map(|at| &args[*at]).collect();
            let types: Vec<Ty> = all.iter().map(|at| types[*at].clone()).collect();
            let made: Vec<Made> = all.iter().map(|at| made[*at]).collect();
            self.unheld_beside(&nodes, &types, &made);
        }
    }
}
