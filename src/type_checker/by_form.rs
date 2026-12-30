// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The checks of a file that look for one form each. They run where the form stands.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use super::{alias_cycles, constant_arms, duplicate_structs, grad_rules};
use super::{infinite_float, near_attribute, print_order};
use crate::ast::Module;
use crate::diagnostics::Diagnostic;
use crate::parser::forms::Forms;

#[cfg(feature = "std-surface")]
mod entry_point;

type Found = Vec<Diagnostic>;

/// The checks of the declarations. The first one compares constants too, not only types.
pub(super) fn declared(
    forms: Forms,
    module: &Module,
    src: &str,
    file: Option<&str>,
    out: &mut Found,
) {
    if forms.declares {
        duplicate_structs::check(&module.items, src, file, out);
    }
    #[cfg(feature = "std-surface")]
    if forms.functions {
        entry_point::check(&module.items, src, file, out);
    }
    if forms.types {
        alias_cycles::check(module, src, file, out);
    }
}

/// The checks behind all others.
pub(super) fn rest(forms: Forms, module: &Module, src: &str, file: Option<&str>, out: &mut Found) {
    if forms.gradients {
        grad_rules::check(module, src, file, out);
    }
    if forms.floats || forms.matches {
        infinite_float::check(module, src, file, out);
    }
    if forms.matches {
        constant_arms::check(module, src, file, out);
    }
    if forms.attributes {
        near_attribute::check(module, src, file, out);
    }
    if forms.prints {
        print_order::check(module, src, file, out);
    }
}
