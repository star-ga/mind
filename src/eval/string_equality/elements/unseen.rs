// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value whose record nobody can tell: the module that writes the type sees no record of that
//! name, and the program has several. The value comes from a third module, so the record of the
//! module that reads it is another one. A read of a field is refused, and so is a place that has a
//! known record. The value itself may be stored and handed on.

use crate::ast::Node;
#[cfg(feature = "cross-module-imports")]
use crate::project::std_struct_schema::choices;
use crate::project::std_struct_schema::unseen_parts;

use super::super::borders::{refused, shown};
use super::super::facts::{Decls, Env, Fact};
use super::super::{Refused, RefusedKind};

/// Is `name` the name of such a record?
pub(in super::super) fn is_unseen(name: &str) -> bool {
    unseen_parts(name).is_some()
}

/// The first such record in `fact`.
fn first(fact: &Fact) -> Option<&str> {
    match fact {
        Fact::Record(name) => is_unseen(name).then_some(name),
        Fact::Elems(of, _) | Fact::Vec(of) => first(of),
        Fact::Map(value, key) => first(&key.0).or_else(|| first(value)),
        Fact::Sum(ok, err, _) => first(ok).or_else(|| first(err)),
        Fact::Tuple(parts, _) => parts.iter().find_map(first),
        _ => None,
    }
}

/// What to write so that the record in one of `facts` is known.
pub(super) fn way(facts: [&Fact; 2]) -> Option<String> {
    let (name, module) = unseen_parts(facts.into_iter().find_map(first)?)?;
    #[cfg(feature = "cross-module-imports")]
    let all = crate::ir::with_global_enums(|g| choices(g, name));
    #[cfg(not(feature = "cross-module-imports"))]
    let all: Vec<String> = Vec::new();
    let one = shown(all.first()?);
    let lib = all[0].rsplit_once('.')?.0;
    let lib = lib.strip_prefix("crate.").unwrap_or(lib);
    let all: Vec<String> = all.iter().map(|key| shown(key)).collect();
    let all = all.join("`, `");
    Some(format!(
        "`{module}` writes `{name}`, neither declares nor imports a record of that name, and the \
         program has several. In `{module}`, import the module of the right one and write its name \
         with the module (`{all}`): `import {lib};` and `{one}`"
    ))
}

impl Decls {
    /// The refusal of `node` when it reads or stores a field of such a value.
    pub(in super::super) fn unseen_field(&self, node: &Node, env: &Env) -> Option<Refused> {
        let (Node::FieldAccess { receiver, span, .. } | Node::FieldAssign { receiver, span, .. }) =
            node
        else {
            return None;
        };
        #[cfg(feature = "cross-module-imports")]
        if crate::ir::with_global_enums(|g| g.owned_layouts.is_empty()) {
            return None;
        }
        let of = self.value_fact(receiver, env);
        let name = matches!(&of, Fact::Record(name) if is_unseen(name)).then(|| first(&of))??;
        let way = way([&of, &of])?;
        let text = format!("a record with known fields here, and this is a `{name}`: {way}");
        Some(refused(RefusedKind::Type, *span, text))
    }
}
