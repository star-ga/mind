// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The name of a closure has no value.
//!
//! The desugar keeps what a closure captures in a record, and a `let` binds the closure's name to
//! it. Each read of that name is refused (E2037), so the read gives no value here, also through
//! another name, and no operator and no place reports it a second time.

use std::collections::BTreeSet;

use crate::ast::{Module, Node, Span};

use super::{Bound, CLOSURE_RECORD, Decls, Env, Fact};

/// The records that hold what a closure captures. The desugar names each one by its own position,
/// so a struct that a program declares is none.
pub(super) fn environments(module: &Module) -> BTreeSet<String> {
    let of = |item: &Node| match item {
        Node::StructDef { name, span, .. } => {
            (*name == format!("{CLOSURE_RECORD}{}", span.start())).then(|| name.clone())
        }
        _ => None,
    };
    module.items.iter().filter_map(of).collect()
}

impl Decls {
    /// Is the name at `span` written with its module, `lib.K`?
    fn is_written(&self, span: Span) -> bool {
        self.qualifiers.contains_key(&(span.start(), span.end()))
    }

    /// The local that the name at `span` stands for. `lib.K` is the name of that module, also
    /// where a local `K` is in scope.
    pub(in super::super) fn local<'e>(
        &self,
        name: &str,
        span: Span,
        env: &'e Env,
    ) -> Option<&'e Bound> {
        env.get(name).filter(|_| !self.is_written(span))
    }

    /// Is `bound` the name of a closure? Only a `let` binds one. A lifted body takes the record
    /// as a parameter and reads each capture out of it, and a parameter has a `shape`.
    pub(in super::super) fn names_closure(&self, bound: &Bound) -> bool {
        bound.shape.is_none()
            && matches!(&bound.fact, Fact::Record(record) if self.closures.contains(record))
    }

    /// The fact of the name at `span`.
    pub(in super::super) fn name_fact(&self, name: &str, span: Span, env: &Env) -> Fact {
        match self.local(name, span, env) {
            Some(bound) if self.names_closure(bound) => Fact::Never,
            Some(bound) => bound.fact.clone(),
            // A constant of this module is not the one of `lib` either.
            None if self.is_written(span) => self.outer_fact(name),
            None => self.global_fact(name),
        }
    }
}
