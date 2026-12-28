// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What is known of the collections in the body of a match arm.

use std::collections::HashMap;

use super::{collect_pattern_bindings, refusals};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span};
use crate::scope_map::ScopeMap;

/// The names of the arm are new names: nothing that is known of an older name with the same
/// spelling holds for them. A name for the whole matched value has the facts of that value, and
/// the struct that `owners` gives for the arm.
pub(super) fn of(
    scrutinee: &Node,
    arm: &MatchArm,
    owners: &HashMap<Span, String>,
    scope: &ScopeMap<()>,
    types: &ScopeMap<String>,
) -> (ScopeMap<()>, ScopeMap<String>) {
    let (mut inner, mut inner_types) = (scope.clone(), types.clone());
    let mut names = Vec::new();
    collect_pattern_bindings(&arm.pattern, &mut names);
    for name in &names {
        inner.remove(name);
        inner_types.remove(name);
    }
    let Pattern::Ident(name) = &arm.pattern else {
        return (inner, inner_types);
    };
    if let Node::Lit(Literal::Ident(of), _) = scrutinee {
        inner.extend(scope.contains_key(of).then(|| (name.clone(), ())));
        inner_types.extend(types.get(of).map(|ty| (name.clone(), ty.clone())));
    }
    refusals::facts_in_binder(name, owners.get(&arm.span), &inner, &inner_types)
}
