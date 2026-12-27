// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `fn main` gives the exit status of the program, so its result is a number or nothing. A text, a
//! record, a list or another value with parts would leave its address there. It takes no parameter,
//! or the two that the system fills: `fn main(argc: i64, argv: i64)`.
//
// Rust today; the MIND replacement is the declaration pass of the self-hosted checker.

use super::super::{TYPE_ERR_CODE, diag_from_span, nerve_walk};
use crate::ast::{FnDefData, Literal, Node, Span, TypeAnn};
use crate::diagnostics::{Diagnostic, NARROWING_CODE, severity_of};
use crate::eval::string_equality::{LATER, LATER_IS_REFUSED};
use crate::eval::type_aliases::LocalTypeAliases;

/// The number types of a result, by the names that the parser keeps as names.
const NUMBERS: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize", "isize", "f32", "f64", "bool",
    "unit", "()",
];

/// Refuse each other form of `fn main` among `items`.
pub(super) fn check(items: &[Node], src: &str, file: Option<&str>, out: &mut Vec<Diagnostic>) {
    for item in items {
        let Node::FnDef(def, span) = item else {
            continue;
        };
        if def.name != "main" || def.is_test {
            continue;
        }
        let aliases = LocalTypeAliases::new(items);
        let resolve = |ty: &TypeAnn| aliases.resolve_with_imports(ty);
        let mut refuse = |at: Span, code: &'static str, text: String| {
            let mut found = diag_from_span(src, file, text, at, code);
            found.severity = severity_of(code);
            out.push(found);
        };
        if let Some(param) = def
            .params
            .first()
            .filter(|_| !takes_arguments(def, &resolve))
        {
            let text = "`fn main` takes no parameter, for no caller fills one: write `fn main() -> \
                 i64`, or `fn main(argc: i64, argv: i64) -> i64` for the arguments of the program";
            // A parameter that nobody reads changes no value of the program.
            match LATER_IS_REFUSED || def.params.iter().any(|param| is_read(def, &param.name)) {
                true => refuse(param.span, TYPE_ERR_CODE, text.to_string()),
                false => refuse(param.span, NARROWING_CODE, format!("{text}{LATER}")),
            }
        }
        if def
            .ret_type
            .as_ref()
            .is_some_and(|ty| !is_status(&resolve(ty)))
        {
            let text = "the result of `fn main` is the exit status of the program, a number: write \
                 `fn main() -> i64` and return the status, or `fn main()` for the status 0, and \
                 give any other value out with `print`";
            refuse(*span, TYPE_ERR_CODE, text.to_string());
        }
    }
}

/// Does the body of `def` read `name`?
fn is_read(def: &FnDefData, name: &str) -> bool {
    let reads = |node: &Node| matches!(node, Node::Lit(Literal::Ident(read), _) if read == name);
    def.body.iter().any(|item| nerve_walk::any(item, &reads))
}

/// Are the parameters of `def` the count and the address of the arguments of the program?
fn takes_arguments(def: &FnDefData, resolve: &dyn Fn(&TypeAnn) -> TypeAnn) -> bool {
    let whole = |ty: &TypeAnn| matches!(resolve(ty), TypeAnn::ScalarI64);
    def.params.len() == 2 && def.params.iter().all(|param| whole(&param.ty))
}

/// Is `ty` nothing or a number? The status of a float is 0. A tensor is the value whose gradient
/// the autodiff pass takes.
fn is_status(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarU32
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool
        | TypeAnn::Tensor { .. }
        | TypeAnn::DiffTensor { .. } => true,
        TypeAnn::Named(name) => NUMBERS.contains(&name.as_str()),
        TypeAnn::Tuple { elements } => elements.is_empty(),
        _ => false,
    }
}
