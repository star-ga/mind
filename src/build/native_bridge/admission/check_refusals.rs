// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The diagnostics of the type checker that the native backend refuses on.

use super::render;
use super::site::item_at;
use crate::ast::{Module, Node};
use crate::diagnostics::{
    Diagnostic, HIGH_BITS, LOOP_BOUND, LOST_STATUS, PRINT_ORDER_CODE, Severity,
};
use crate::eval::string_equality::refusals::is_way;
use crate::project::toolchain_pin::MLIR_OR;
use crate::type_checker::{is_number_outside, resolve};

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

/// A warning that a native build tells: a value that a `main` without a result type ends in, the
/// bits of a number above the largest `i64`, a number that its type does not hold, and a `print` that
/// 0.10.8 wrote in another order.
fn is_told(found: &Diagnostic) -> bool {
    found.message.starts_with(LOST_STATUS)
        || found.message.contains(HIGH_BITS)
        || found.code == PRINT_ORDER_CODE
        || is_number_outside(found)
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

/// `found` at their places, and the functions that they stand in. The names go behind the last
/// place, each one time, in the order of the refusals.
fn shown(found: &[Diagnostic], ast: &Module, text: &str) -> String {
    let mut items = Vec::new();
    for span in found.iter().filter_map(|d| d.span.as_ref()) {
        let item = item_at(ast, span.start_in(text));
        items.extend(item.filter(|item| !items.contains(item)));
    }
    let shown = render(found, text);
    match items.is_empty() {
        true => shown,
        false => format!("{shown}\n  in {}", items.join(", ")),
    }
}

/// A value that the parameter of a C function cannot hold: the call would pass its low bits.
fn is_c_argument(diag: &Diagnostic) -> bool {
    diag.message.starts_with("a C argument of type")
}

/// Refuse the check-time lowering refusals (E2038, E2300, E2301) BEFORE lowering, as the type
/// check of `mindc build` does. The bridge lowers the merged image directly; without this gate a
/// refused construct reached lowering's backstop, which panics instead of refusing the build. A
/// float at the place of an integer is given back, as the type errors of [`refuse_checked`] are.
pub(in crate::build::native_bridge) fn refuse_check_time_lowering(
    ast: &Module,
    text: &str,
    path: &str,
) -> Result<Vec<Diagnostic>, String> {
    let written = ast;
    // As in the type check a method is a function of the program: the one of a `struct vec` has the
    // name of a function of std. The lane refuses a trait by its own key.
    let has_methods = |item: &Node| matches!(item, Node::ImplBlock { .. });
    let functions = ast.items.iter().any(has_methods).then(|| {
        let mut module = ast.clone();
        let _ = crate::eval::desugar_traits(&mut module, text, Some(path));
        module
    });
    let ast = functions.as_ref().unwrap_or(ast);
    let mut refusals = Vec::new();
    crate::type_checker::lowering_refusals::check(ast, text, Some(path), &mut refusals);
    // A warning is printed and refuses nothing.
    let refusals = crate::diagnostics::report_sign_changes(refusals, text);
    let of_class = |d: &Diagnostic| d.code == TYPE_CODE && d.help.as_deref().is_some_and(is_way);
    let (class, refusals): (Vec<_>, Vec<_>) = refusals.into_iter().partition(of_class);
    if refusals.is_empty() {
        return Ok(class);
    }
    Err(shown(&refusals, written, text))
}

/// Refuse unresolved names and literals out of range, using the type checker's own diagnostics.
/// The type errors and the warnings that this build tells are given back: [`refuse_types`] reads them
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
    .filter(|d| d.severity == Severity::Error || is_told(d))
    .partition(|d| {
        NAME_FATAL_CODES.contains(&d.code) || d.code == LITERAL_RANGE_CODE || is_c_argument(d)
    });
    if fatal.is_empty() {
        return Ok(others);
    }
    if (fatal.iter()).all(|d| d.code == LITERAL_RANGE_CODE || is_c_argument(d)) {
        return Err(format!(
            "{}\nNo artifact written.",
            shown(&fatal, &ast, text)
        ));
    }
    Err(format!(
        "{}\n`{path}`: unresolved name(s) above; the native backend refuses a program it \
         cannot lower. No artifact written. (native.unresolved_name)",
        shown(&fatal, &ast, text)
    ))
}

/// The refusal of the type errors of `found`, when it has one.
pub(in crate::build::native_bridge) fn type_errors(
    found: &[Diagnostic],
    ast: &Module,
    text: &str,
    path: &str,
) -> Option<String> {
    let of_type = |d: &&Diagnostic| !is_told(d) && d.code == TYPE_CODE;
    let types: Vec<_> = found.iter().filter(of_type).cloned().collect();
    (!types.is_empty()).then(|| {
        format!(
            "{}\n`{path}`: a value of another type stands where a type is declared. No artifact \
             written. (native.type_mismatch)",
            shown(&types, ast, text)
        )
    })
}

/// Refuse a program that the lane takes and that has one of the type errors `found`: the check and
/// the MLIR build refuse it too. The parameters of the entry have a key of their own. A program
/// that is taken is told of these warnings.
pub(in crate::build::native_bridge) fn refuse_types(
    found: Vec<Diagnostic>,
    ast: &Module,
    text: &str,
    path: &str,
) -> Result<(), String> {
    super::refuse_entry_main_with_params(ast, path)?;
    if let Some(refusal) = type_errors(&found, ast, text, path) {
        return Err(refusal);
    }
    let told: Vec<_> = found.into_iter().filter(is_told).collect();
    let bound = |d: &&Diagnostic| d.message.contains(LOOP_BOUND);
    let bounds = told.iter().filter(bound).cloned();
    let bounds: Vec<_> = bounds
        .map(|d| Diagnostic {
            severity: Severity::Error,
            ..d
        })
        .collect();
    if !bounds.is_empty() {
        return Err(format!(
            "{}\n`{path}`: a native loop counts with signed numbers and does not reach this \
             one: write a bound of the type `i64`{MLIR_OR}. No artifact written. \
             (native.loop_bound)",
            shown(&bounds, ast, text)
        ));
    }
    if !told.is_empty() {
        eprintln!("{}", render(&told, text));
    }
    Ok(())
}
