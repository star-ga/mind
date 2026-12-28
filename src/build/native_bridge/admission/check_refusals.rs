// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The diagnostics of the type checker that the native backend refuses on.

use super::render;
use crate::ast::Module;
use crate::diagnostics::{Diagnostic, LOST_STATUS, Severity};
use crate::project::toolchain_pin::MLIR_OR;
use crate::type_checker::resolve;

/// The type-check codes whose construct lowering cannot materialise.
const NAME_FATAL_CODES: [&str; 3] = [
    resolve::UNKNOWN_IDENT_CODE,
    resolve::UNKNOWN_VARIANT_CODE,
    crate::type_checker::FN_AS_VALUE_CODE,
];

/// A literal over the limit of its place: lowering would keep another number.
const LITERAL_RANGE_CODE: &str = "E2408";

/// A value of another type than the declared one.
const TYPE_CODE: &str = "E2001";

/// The warning for a value that a `main` without a result type ends in.
fn is_lost_status(found: &Diagnostic) -> bool {
    found.message.starts_with(LOST_STATUS)
}

/// The refusal of a name that two modules declare, when `found` has it: each file has its own names,
/// and a native image has one list of them.
pub(in crate::build::native_bridge) fn declared_twice(
    found: &[Diagnostic],
    path: &str,
) -> Option<String> {
    // A parameter or a field that stands two times is a fault of its own file.
    let item = |d: &&Diagnostic| {
        d.message
            .contains("is declared two times: as a function here")
    };
    let twice = found.iter().find(|d| d.code == "E2720").filter(item)?;
    let name = twice.message.split('`').nth(1)?;
    Some(format!(
        "`{path}`: `{name}` is defined two times in the linked closure, and a native image has one \
         list of names: give one of them another name{MLIR_OR}. No artifact written. \
         (closure.duplicate_definition)"
    ))
}

/// Refuse unresolved names and literals out of range, using the type checker's own diagnostics.
/// The type errors and the lost status of a `main` are given back: [`refuse_types`] reads them
/// behind the rules of the lane.
pub(in crate::build::native_bridge) fn refuse_checked(
    ast: &Module,
    text: &str,
    path: &str,
) -> Result<Vec<Diagnostic>, String> {
    // A trait with no method has no code, and the type check knows only programs without traits.
    let mut ast = std::borrow::Cow::Borrowed(ast);
    if ast.items.iter().any(super::empty_trait) {
        ast.to_mut().items.retain(|n| !super::empty_trait(n));
    }
    let (fatal, others): (Vec<_>, Vec<_>) = crate::type_checker::check_module_types_in_file(
        &ast,
        text,
        Some(path),
        &crate::type_checker::TypeEnv::default(),
    )
    .into_iter()
    .filter(|d| d.severity == Severity::Error || is_lost_status(d))
    .partition(|d| NAME_FATAL_CODES.contains(&d.code) || d.code == LITERAL_RANGE_CODE);
    if fatal.is_empty() {
        return Ok(others);
    }
    if fatal.iter().all(|d| d.code == LITERAL_RANGE_CODE) {
        return Err(format!("{}\nNo artifact written.", render(&fatal, text)));
    }
    Err(format!(
        "{}\n`{path}`: unresolved name(s) above; the native backend refuses a program it \
         cannot lower. No artifact written. (native.unresolved_name)",
        render(&fatal, text)
    ))
}

/// Refuse a program that the lane takes and that has one of the type errors `found`: the check and
/// the MLIR build refuse it too. The parameters of the entry have a key of their own. A program
/// that is taken is told of each value that its `main` ends in and that is not its status.
pub(in crate::build::native_bridge) fn refuse_types(
    found: Vec<Diagnostic>,
    ast: &Module,
    text: &str,
    path: &str,
) -> Result<(), String> {
    super::refuse_entry_main_with_params(ast, path)?;
    let (lost, found): (Vec<_>, Vec<_>) = found.into_iter().partition(is_lost_status);
    let types: Vec<_> = found.into_iter().filter(|d| d.code == TYPE_CODE).collect();
    if types.is_empty() {
        if !lost.is_empty() {
            eprintln!("{}", render(&lost, text));
        }
        return Ok(());
    }
    Err(format!(
        "{}\n`{path}`: a value of another type stands where a type is declared. No artifact \
         written. (native.type_mismatch)",
        render(&types, text)
    ))
}
