// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The diagnostics of the type checker that the native backend refuses on.

use super::render;
use crate::ast::Module;
use crate::diagnostics::{Diagnostic, Severity};
use crate::type_checker::resolve;

/// The type-check codes whose construct lowering cannot materialise.
const NAME_FATAL_CODES: [&str; 3] = [
    resolve::UNKNOWN_IDENT_CODE,
    resolve::UNKNOWN_VARIANT_CODE,
    crate::type_checker::FN_AS_VALUE_CODE,
];

/// A literal over the limit of its place: lowering would keep another number.
const LITERAL_RANGE_CODE: &str = "E2408";

/// A value that the parameter of a C function cannot hold: the call would pass its low bits.
fn is_c_argument(diag: &Diagnostic) -> bool {
    diag.message.starts_with("a C argument of type")
}

/// Refuse unresolved names and literals out of range, using the type checker's own diagnostics.
pub(in crate::build::native_bridge) fn refuse_checked(
    ast: &Module,
    text: &str,
    path: &str,
) -> Result<(), String> {
    let fatal: Vec<Diagnostic> = crate::type_checker::check_module_types_in_file(
        ast,
        text,
        Some(path),
        &crate::type_checker::TypeEnv::default(),
    )
    .into_iter()
    .filter(|d| d.severity == Severity::Error)
    .filter(|d| {
        NAME_FATAL_CODES.contains(&d.code) || d.code == LITERAL_RANGE_CODE || is_c_argument(d)
    })
    .collect();
    if fatal.is_empty() {
        return Ok(());
    }
    if (fatal.iter()).all(|d| d.code == LITERAL_RANGE_CODE || is_c_argument(d)) {
        return Err(format!("{}\nNo artifact written.", render(&fatal, text)));
    }
    Err(format!(
        "{}\n`{path}`: unresolved name(s) above; the native backend refuses a program it \
         cannot lower. No artifact written. (native.unresolved_name)",
        render(&fatal, text)
    ))
}
