// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names of std that a program may not declare.
//!
//! A compiler with the mark `nbowns01` keeps the names of the std text apart from those of the
//! program (`examples/mindc_mind/nb_own_names.mind`): the name of the program wins, and a std body
//! means std. So no name is refused, also none that the program imports: a new function of std must
//! not stop a program that has one of its name. A file that means the one of std beside it is refused
//! before (`native_scope::names_apart`). For a compiler without the mark a std body would call the
//! function of the program: there each name of std stays refused.

use std::collections::{BTreeMap, BTreeSet};

use super::namespace::omit_private_seed_in;
use crate::ast::Module;
use crate::ir::native_closure::ClosureRejection;
use crate::ir::native_lane_profile::LaneSeed;

/// The names that a definition of the program may not have: none for a compiler with the mark, else
/// `reserved`, each function of the std text.
pub(super) fn refused(seed: &LaneSeed, reserved: &BTreeSet<String>) -> BTreeSet<String> {
    match seed.own_names() {
        true => BTreeSet::new(),
        false => reserved.clone(),
    }
}

/// Whether the image goes without the std text ([`omit_private_seed_in`]). A program that needs
/// the text keeps it, and is refused only for a name of the second set, the one of [`refused`].
pub(super) fn omit_seed(
    ast: &Module,
    seed: &LaneSeed,
    [reserved, refused]: [&BTreeSet<String>; 2],
    bindings: &BTreeMap<String, usize>,
) -> Result<bool, ClosureRejection> {
    let omits = |names| omit_private_seed_in(ast, seed.modules(), seed.sources(), names, bindings);
    omits(reserved).or_else(|_| omits(refused))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_refused_only_for_a_compiler_without_the_mark() {
        let reserved = BTreeSet::from(["push".to_string()]);
        let of = |marked| refused(&LaneSeed::new(&[], &[]).with_own_names(marked), &reserved);
        assert_eq!((of(true), of(false)), (BTreeSet::new(), reserved.clone()));
    }
}
