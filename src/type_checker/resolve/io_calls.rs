// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The four write functions of the `io` module, which a program calls without an import:
//! `print`, `println`, `eprint` and `eprintln`.
//!
//! They are no keywords and no names of a value. A call is one of them only when nothing else
//! claims its name: a function, a constant, a local or an import of the program wins. The name
//! pass decides that, for the check and for the lowering.
//! (`print(..)` as a statement is a form of the parser and never reaches this file.)

const NAMES: [&str; 4] = ["print", "println", "eprint", "eprintln"];

/// Whether `name` is one of the four. Without the std surface no engine writes them.
pub(crate) fn is_name(name: &str) -> bool {
    cfg!(feature = "std-surface") && NAMES.contains(&name)
}

/// Whether only functions without `pub` of other modules have `name`: such a function takes
/// part in no lookup of a name in another module. That holds for `print` alone: a function of
/// the program wins over `println`, `eprint` and `eprintln`, with `pub` or without.
#[cfg(feature = "cross-module-imports")]
pub(super) fn only_unshown(name: &str) -> bool {
    let owner = crate::qualified_enums::current_module_path();
    name == "print" && crate::project::active_module_table::only_unshown(owner.as_deref(), name)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn only_unshown(_name: &str) -> bool {
    false
}
