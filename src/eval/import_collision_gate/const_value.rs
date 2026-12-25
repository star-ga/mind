// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! What a constant of a module holds, as far as it can be told from its text.

use crate::ast::{Literal, Node, TypeAnn};
use crate::project::active_module_table::owned_consts::given::declaration;
use crate::project::active_module_table::owned_consts::number::{self, Number};
use crate::type_checker::nerve_walk;

use super::world::World;

/// The constants that are followed for one number at most.
const STEPS: u32 = 256;

/// The type `ty` that module `path` writes, with its aliases read; no written type is `i64`.
pub(super) fn written_type(world: &World, path: &str, ty: Option<&TypeAnn>) -> TypeAnn {
    let Some(ty) = ty else {
        return TypeAnn::ScalarI64;
    };
    let items = &world.units[path].module.items;
    let local = crate::eval::type_aliases::LocalTypeAliases::new(items).resolve(ty);
    crate::qualified_enums::canonical_type_from(&local, path)
}

/// The number and the type of the constant `name` of `path`, where they can be told.
pub(super) fn number(world: &World, path: &str, name: &str) -> Option<(i64, TypeAnn)> {
    let mut left = STEPS;
    let (number, ty) = follow(world, path, name, &mut left)?;
    Some((number, ty.unwrap_or(TypeAnn::ScalarI64)))
}

fn follow(world: &World, path: &str, name: &str, left: &mut u32) -> Option<Number> {
    *left = left.checked_sub(1)?;
    let (ty, value) = declaration(&world.units[path].module.items, name)?;
    let found = number::of(value, &mut |read, span| match super::constants_of(
        world, path, read, span,
    )[..]
    {
        [one] => follow(world, one, read, left),
        _ => None,
    })?;
    match ty {
        Some(ty) => number::typed(found.0, &written_type(world, path, Some(ty))),
        None => Some(found),
    }
}

/// Is `value` written with literal values only, so that another text is another value?
pub(super) fn literal(value: &Node) -> bool {
    !nerve_walk::any(value, &|node: &Node| {
        !matches!(
            node,
            Node::Lit(Literal::Int(_) | Literal::Float(_) | Literal::Str(_), _)
                | Node::ArrayLit { .. }
                | Node::StructLit { .. }
                | Node::Tuple { .. }
                | Node::Neg { .. }
        )
    })
}
