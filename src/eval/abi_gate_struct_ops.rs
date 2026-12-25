// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Operation-scoped runnable capability checks for fixed-array struct fields.

use crate::ast::{Module, Node, Span as AstSpan};
use crate::diagnostics::{Diagnostic, Span};

const PHASE: &str = "lower";
const HELP: &str = "the shipped backend lowers only the shipped scalar-cell ABI; this construct is not yet \
     lowerable to a runnable artifact (RUNS burndown). Run it with the `mind` interpreter, or keep \
     the compiled path to the supported scalar-cell subset.";

fn mk(src: &str, file: Option<&str>, span: AstSpan, code: &'static str, msg: String) -> Diagnostic {
    Diagnostic::error(PHASE, code, msg)
        .with_span(Span::from_offsets(src, span.start(), span.end(), file))
        .with_help(HELP)
}

/// Fixed arrays remain valid source-level types and are available through the
/// inspection/IR surfaces. The inline struct-field ABI materializes i64/f64 and
/// the existing i8/u8/i16/u16 cells, however, so a runnable artifact must
/// refuse an actual construction/access/update of any other fixed-array field
/// before MLIR/code emission. Declaration-only fields are deliberately ignored:
/// they have no lowering operation and retain the base125 runnable behavior.
#[cfg(feature = "std-surface")]
pub(super) fn check_fixed_struct_array_operations(
    module: &Module,
    ir: &crate::ir::IRModule,
    src: &str,
    file: Option<&str>,
    out: &mut Vec<Diagnostic>,
) {
    let receiver_types = crate::eval::struct_resolver::build_field_access_types(module);
    let mut seen = std::collections::HashSet::new();

    let mut report = |owner: &str, field: &str, span: AstSpan| {
        if !crate::eval::lower::fixed_array_struct::fixed_array_field_unsupported(ir, owner, field)
            || !seen.insert(span)
        {
            return;
        }
        out.push(mk(
            src,
            file,
            span,
            "lower::fixed_struct_array_cell",
            format!(
                "fixed struct-array field `{owner}.{field}` is not lowerable to a runnable artifact: only i64/f64 and i8/u8/i16/u16 scalar cells are supported"
            ),
        ));
    };
    for item in &module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
            Node::StructLit { name, fields, span } => {
                for field in fields {
                    report(name, &field.name, *span);
                }
            }
            Node::FieldAccess { field, span, .. } | Node::FieldAssign { field, span, .. } => {
                if let Some(owner) = receiver_types.get(span) {
                    report(owner, field, *span);
                }
            }
            _ => {}
        });
    }
}
