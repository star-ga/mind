// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! RFC 0012 Phase C.1/C.2: `[deterministic]`, `[target(...)]` and `[q16]`.

mod callees;

use super::{FxBuild, Pretty, diag_from_span};
use crate::ast::{FnDefData, Module, Node, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;
use callees::{
    Callees, Receivers, collect_call_targets, collect_let_tensor_dtypes, collect_module_fndefs,
    implicit_external_determinism,
};
use std::collections::HashMap;

// ── RFC 0012 Phase C.1 — function-annotation checks ───────────────────
//
// Reads the attribute list recorded inert on `FnDef` by Phase C.0 and
// enforces the determinism / target / q16 contracts of RFC 0012 §5.1-5.4.
// Purely additive: only functions that opt in via `[deterministic]`,
// `[target(...)]`, or `[q16]` are checked. Un-annotated code and foreign
// attributes are untouched, so no previously-compiling program can fail.

/// Backend-target vocabulary accepted by `[target(...)]`. Mirrors the
/// mindc CLI `parse_target` set (canonical names + documented aliases)
/// plus `q16`, the RFC 0012 §5.3 deterministic fixed-point pseudo-target.
const VALID_TARGET_NAMES: &[&str] = &[
    "cpu",
    "gpu",
    "cuda",
    "rocm",
    "metal",
    "webgpu",
    "tpu",
    "npu",
    "ane",
    "hexagon",
    "lpu",
    "groq",
    "dpu",
    "smartnic",
    "bluefield",
    "fpga",
    "hls",
    "cerebras",
    "wse",
    "wse2",
    "wse3",
    "q16",
];

const DET_NONDET_CODE: &str = "determinism::nondeterministic_in_deterministic";
const DET_UNKNOWN_TARGET_CODE: &str = "determinism::unknown_target";
const DET_FLOAT_IN_Q16_CODE: &str = "determinism::float_in_q16_fn";

impl crate::ast::Attribute {
    /// `#[deterministic]`, or `#[q16]`, which includes it (RFC 0012 §5.3).
    pub(crate) fn marks_deterministic(&self) -> bool {
        matches!(self.name.as_str(), "deterministic" | "q16")
    }
}

/// A function's RFC 0012 annotation state, derived from its `attrs`.
#[derive(Default)]
struct FnAnnot {
    deterministic: bool,
    q16: bool,
}

/// `[q16]` is shorthand for `[deterministic] [target(q16)]` (§5.3), so a
/// `[q16]` function is deterministic by construction.
fn fn_annot(attrs: &[crate::ast::Attribute]) -> FnAnnot {
    let mut a = FnAnnot::default();
    for at in attrs {
        a.q16 |= at.name == "q16";
        a.deterministic |= at.marks_deterministic();
    }
    a
}

/// RFC 0012 Phase C.1/C.2 — enforce the function-annotation contracts.
///
/// Visits every `FnDef` at the top level AND inside `module { }` blocks
/// (Phase C.2 closed the prior module-block coverage gap). Purely additive:
/// only functions that opt in via annotations are checked.
pub(super) fn check_determinism_annotations(
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    // Flatten all FnDefs (top-level + module-block-nested) once.
    let mut fndefs: Vec<&Node> = Vec::new();
    collect_module_fndefs(&module.items, &mut fndefs);
    if fndefs.is_empty() {
        return;
    }
    let _std_world = crate::std_qualified::Guard::install(module);

    // Pre-scan: every user-defined function's annotation state, so the
    // determinism call-graph check can resolve callees within this module.
    let mut annots: HashMap<&str, FnAnnot, FxBuild> = HashMap::default();
    for item in &fndefs {
        if let Node::FnDef(fd, _) = item {
            let name = &fd.name;
            let attrs = &fd.attrs;
            annots.insert(name.as_str(), fn_annot(attrs));
        }
    }

    let types: std::cell::OnceCell<Receivers> = std::cell::OnceCell::new();
    let callees = std::cell::OnceCell::new();
    for item in &fndefs {
        let Node::FnDef(fd, span) = item else {
            continue;
        };
        let FnDefData {
            name,
            params,
            ret_type,
            body,
            attrs,
            ..
        } = &**fd;
        let a = fn_annot(attrs);

        // Check 0 — float-bearing tuple return fail-loud. An all-i64 tuple is a
        // heap aggregate (`__mind_alloc(8*n)` + per-slot `__mind_store_i64`)
        // returned by its base pointer (i64) — exactly like a `#[repr(C)]` struct
        // return — and the caller takes it apart with `let (a, b) = …`, so that
        // case is legal. But the aggregate stores/loads every slot AS i64, so a
        // FLOAT element (`f32`/`f64`) would have its bits reinterpreted; reject
        // that case with a clear diagnostic (it otherwise surfaces as a cryptic
        // `non-i64 argument to __mind_store_i64` at MLIR build). Nested tuples and
        // struct elements are themselves heap pointers (i64), so they are safe.
        #[cfg(not(feature = "std-surface-experimental"))]
        if let Some(TypeAnn::Tuple { elements }) = ret_type {
            let has_float = elements.iter().any(|e| {
                matches!(e, TypeAnn::ScalarF32 | TypeAnn::ScalarF64)
                    || matches!(e, TypeAnn::Named(n) if n == "f32" || n == "f64")
            });
            if has_float {
                errs.push(diag_from_span(
                    src,
                    file,
                    format!(
                        "`{name}` returns a tuple containing a float element; the \
                         all-i64 tuple ABI stores every slot as `i64`, which would \
                         reinterpret the float's bits. Return a `#[repr(C)]` struct \
                         (passed by address) instead, or build with the \
                         `std-surface-experimental` feature \
                         (safety::tuple_return_unsupported)"
                    ),
                    *span,
                    "safety::tuple_return_unsupported",
                ));
            }
        }

        // Check 1 — `[target(...)]` / `[q16]` name validity. Local, no call
        // graph: a malformed or unknown backend name is unambiguously wrong.
        for at in attrs {
            if at.name == "target" {
                match at.args.first() {
                    None => errs.push(diag_from_span(
                        src,
                        file,
                        "`[target(...)]` requires a backend name, e.g. `[target(cpu)]`".to_string(),
                        *span,
                        DET_UNKNOWN_TARGET_CODE,
                    )),
                    Some(t) if !VALID_TARGET_NAMES.contains(&t.as_str()) => {
                        errs.push(diag_from_span(
                            src,
                            file,
                            format!(
                                "unknown target `{t}` on `{name}` (expected one of \
                                 cpu|gpu|tpu|npu|lpu|dpu|fpga|cerebras|q16)"
                            ),
                            *span,
                            DET_UNKNOWN_TARGET_CODE,
                        ));
                    }
                    _ => {}
                }
            }
        }

        // Check 2 — a `[q16]` function may only declare q16 tensors. Checked
        // on declared parameter and return types (sound: declared types are
        // unambiguous; expression-level dtype tracking is Phase C.2).
        if a.q16 {
            for p in params {
                if let TypeAnn::Tensor { dtype, .. } | TypeAnn::DiffTensor { dtype, .. } = &p.ty {
                    if dtype != "q16" {
                        errs.push(diag_from_span(
                            src,
                            file,
                            format!(
                                "parameter `{}` of `#[q16]` fn `{name}` is `Tensor<{dtype},..>`; \
                                 a `#[q16]` function requires q16 tensors",
                                p.name
                            ),
                            p.span,
                            DET_FLOAT_IN_Q16_CODE,
                        ));
                    }
                }
            }
            if let Some(TypeAnn::Tensor { dtype, .. } | TypeAnn::DiffTensor { dtype, .. }) =
                ret_type
            {
                if dtype != "q16" {
                    errs.push(diag_from_span(
                        src,
                        file,
                        format!(
                            "`#[q16]` fn `{name}` returns `Tensor<{dtype},..>`; a `#[q16]` \
                             function requires q16 tensors"
                        ),
                        *span,
                        DET_FLOAT_IN_Q16_CODE,
                    ));
                }
            }
            // C.2+: body-local `let` bindings with a tensor annotation must also
            // be q16 (declared types are unambiguous; full expression-level
            // dtype inference is future work).
            let mut lets = Vec::new();
            for stmt in body {
                collect_let_tensor_dtypes(stmt, &mut lets);
            }
            for (lname, dtype, lspan) in lets {
                if dtype != "q16" {
                    errs.push(diag_from_span(
                        src,
                        file,
                        format!(
                            "`let {lname}` in `#[q16]` fn `{name}` is `Tensor<{dtype},..>`; \
                             a `#[q16]` function requires q16 tensors"
                        ),
                        lspan,
                        DET_FLOAT_IN_Q16_CODE,
                    ));
                }
            }
        }

        // Check 3 — a `[deterministic]` function may only call functions that
        // are themselves deterministic. A callee that resolves to a user fn of
        // the project (this module or an imported one) is deterministic iff it
        // is annotated. Any other callee (std / intrinsic) is judged by the implicit
        // predicate (RFC §5.1 pt 3): `_q16`/`__mind_*` are deterministic;
        // `_f32`/`_f64` floating reductions are not; anything else is unknown
        // and conservatively NOT flagged (no false positives).
        if a.deterministic {
            let mut calls = Vec::new();
            #[cfg(feature = "std-surface")]
            let types = types
                .get_or_init(|| crate::eval::struct_resolver::build_field_access_types(module));
            #[cfg(not(feature = "std-surface"))]
            let types = types.get_or_init(Receivers::default);
            let callees = callees.get_or_init(|| {
                let aliases = LocalTypeAliases::new(&module.items);
                Callees::of_module(module, &aliases)
            });
            for stmt in body {
                collect_call_targets(stmt, (module, types, callees), &mut calls);
            }
            for (callee, cspan, method) in calls {
                // A call written with its module means that module; a bare name
                // means this module first, then the import.
                #[cfg(feature = "cross-module-imports")]
                let imported = crate::project::active_module_table::imported_mark(cspan, &callee);
                #[cfg(not(feature = "cross-module-imports"))]
                let imported: Option<(bool, bool)> = None;
                let local = annots.get(callee.as_str()).map(|an| an.deterministic);
                // A world function of an imported std module goes before a private function
                // of the program (`project::link_names`): the mark of that one says nothing.
                #[cfg(feature = "cross-module-imports")]
                let imported = imported.filter(|(written, _)| {
                    *written
                        || !crate::std_qualified::call_is_world(cspan, &callee)
                        || crate::project::active_module_table::imported_shows(
                            &module.items,
                            &callee,
                        )
                });
                let declared = match imported {
                    Some((true, marked)) => Some(marked),
                    _ => local.or(imported.map(|(_, marked)| marked)),
                };
                let (nondeterministic, hint) = match declared {
                    // The mark cannot be written on a method of an `impl`.
                    Some(false) if method && callees::of_impl(&callee) => (false, ""),
                    Some(false) if method => (
                        true,
                        "declare it as a `#[deterministic]` function or remove the call",
                    ),
                    Some(false) => (true, "annotate it `#[deterministic]` or remove the call"),
                    Some(true) => (false, ""),
                    None => match implicit_external_determinism(&callee, cspan) {
                        Some(false) => {
                            // PRNG / wall-clock / IO builtins get a precise hint;
                            // float reductions keep the q16-variant guidance.
                            let hint = if crate::std_qualified::call_is_world(cspan, &callee)
                                || crate::intrinsics::callee_is_nondeterministic(callee.as_str())
                            {
                                "it is nondeterministic (PRNG / wall-clock / IO) — \
                                 a `#[deterministic]` fn cannot draw entropy or read the world"
                            } else {
                                "its floating-point reductions are not deterministic — \
                                 use the q16 variant or remove the call"
                            };
                            (true, hint)
                        }
                        _ => (false, ""),
                    },
                };
                if nondeterministic {
                    errs.push(diag_from_span(
                        src,
                        file,
                        format!(
                            "`{name}` is `#[deterministic]` but calls non-deterministic \
                             `{callee}`; {hint}"
                        ),
                        cspan,
                        DET_NONDET_CODE,
                    ));
                }
            }
        }
    }
}
