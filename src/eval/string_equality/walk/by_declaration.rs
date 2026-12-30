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
use crate::ast::{Literal, Module, Node, Span};
use crate::type_checker::nerve_walk;

/// Add to `refused` what `module`, the module of `decls`, is refused for by its declarations.
pub(super) fn add_refused(
    mut decls: Decls,
    ordinals: &Ordinals,
    module: &Module,
    refused: &mut Vec<Refused>,
) {
    unknown_types(&decls, module, refused);
    if !decls.contradicted.forget_stores() {
        return;
    }
    let at = |found: &Refused| (found.span.start(), found.span.end());
    let told: BTreeSet<_> = refused.iter().filter(|r| !r.warns()).map(at).collect();
    let walk = Walk::run(decls, ordinals, &[module.items.as_slice()]);
    let new = walk.refused.into_iter();
    refused.extend(new.filter(|r| !r.warns() && !r.kind.is_print() && !told.contains(&at(r))));
}

/// Refuse each type name of a parameter or a result in `module` that nothing declares. A type
/// parameter is a type in its own function only.
fn unknown_types(decls: &Decls, module: &Module, refused: &mut Vec<Refused>) {
    let mut found: Vec<(Span, String)> = Vec::new();
    for item in &module.items {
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
            found.extend(names.into_iter().map(|name| (span, name)));
        }
    }
    if found.is_empty() {
        return;
    }
    // A route that writes only the trace has not read the modules of std that `module` imports. A
    // name that another module of the project hands on is declared there.
    let std = crate::project::stdlib::parsed_stdlib_modules_for(module);
    #[cfg(feature = "cross-module-imports")]
    let project = crate::ir::with_global_enums(|g| g.string_project.clone());
    #[cfg(feature = "cross-module-imports")]
    let others = project.iter().flat_map(|project| &project.modules);
    #[cfg(feature = "cross-module-imports")]
    let others = others.map(|(_, module)| &**module);
    // One file alone has no other module.
    #[cfg(not(feature = "cross-module-imports"))]
    let others = std::iter::empty::<&Module>();
    let mut declared = BTreeSet::new();
    let modules = std.iter().map(|(_, module)| module);
    for module in modules.chain(others).chain([module]) {
        for item in &module.items {
            nerve_walk::walk(item, &mut |node| {
                if let Node::StructDef { name, .. }
                | Node::EnumDef { name, .. }
                | Node::TypeAlias { name, .. } = node
                {
                    declared.insert(name.clone());
                }
            });
        }
    }
    found.retain(|(_, name)| !declared.contains(name));
    let unknown = |(span, name)| borders::refused(RefusedKind::UnknownType, span, name);
    refused.extend(found.into_iter().map(unknown));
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
