// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the declarations alone refuse (see [`super`]).
//!
//! The declared type of a parameter is its type inside of the function, whatever the callers pass.
//! The walks read a slot that gets a value of no known type as maybe a string, so an operator that
//! the declared type refuses passed there in silence. One more walk reads each slot as it is
//! declared, and adds what it refuses. A type name that nothing declares is refused where a
//! function takes or gives it: it is no `i64`.

use std::collections::BTreeSet;

use super::super::facts::{Decls, Env};
use super::super::{Ordinals, Refused, RefusedKind, borders};
use super::Walk;
use crate::ast::{Literal, Node};
use crate::type_checker::nerve_walk;

/// Add to `refused` what `runs`, the statements of the module of `decls`, are refused for by their
/// declarations.
pub(super) fn add_refused(
    mut decls: Decls,
    ordinals: &Ordinals,
    runs: &[&[Node]],
    refused: &mut Vec<Refused>,
) {
    unknown_types(&decls, runs, refused);
    if !decls.contradicted.forget_stores() {
        return;
    }
    let at = |found: &Refused| (found.span.start(), found.span.end());
    let told: BTreeSet<_> = refused.iter().filter(|r| !r.warns()).map(at).collect();
    let walk = Walk::run(decls, ordinals, runs);
    let new = walk.refused.into_iter();
    refused.extend(new.filter(|r| !r.warns() && !r.kind.is_print() && !told.contains(&at(r))));
}

/// Refuse each type name of a parameter or a result in `runs` that nothing declares. A type
/// parameter is a type in its own function only.
fn unknown_types(decls: &Decls, runs: &[&[Node]], refused: &mut Vec<Refused>) {
    for item in runs.iter().flat_map(|run| run.iter()) {
        let (mut params, mut places) = (BTreeSet::new(), Vec::new());
        nerve_walk::walk(item, &mut |node| {
            if let Node::FnDef(fd, span) = node {
                params.extend(fd.type_params.iter().map(String::as_str));
                places.extend(fd.params.iter().map(|p| (&p.ty, p.span)));
                places.extend(fd.ret_type.iter().map(|ty| (ty, *span)));
            }
        });
        for (ty, span) in places {
            let mut names = Vec::new();
            decls.unknown_names(ty, &mut names);
            names.retain(|name| !params.contains(name.as_str()));
            let found = |name| borders::refused(RefusedKind::UnknownType, span, name);
            refused.extend(names.into_iter().map(found));
        }
    }
}

/// Whether `name` is a local number without a written type.
pub(super) fn is_plain_number(env: &Env, name: &str) -> bool {
    let bound = env.get(name);
    bound.is_some_and(|b| b.fact.is_number() && matches!(b.site, Some((_, false))))
}

/// Whether `next` is a `return` that does not read `name`.
pub(super) fn returns_without(name: &str, next: Option<&Node>) -> bool {
    let Some(node @ Node::Return { .. }) = next else {
        return false;
    };
    let mut read = false;
    nerve_walk::walk(node, &mut |node| {
        read |= match node {
            Node::Lit(Literal::Ident(read), _) => read == name,
            Node::Call { callee, .. } => callee == name,
            _ => false,
        }
    });
    !read
}
