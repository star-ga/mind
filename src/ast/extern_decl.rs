// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of an `extern "C"` block.

use super::{Param, Span, TypeAnn};

/// The binding of an `extern "C"` block: where each fn's code address comes from.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ExternBinding {
    /// No clause: the base C libraries of the target.
    #[default]
    Base,
    /// `bind("<soname>")`: the shared library the loader finds by this name.
    Library(String),
    /// `bind(.address)`: a C prototype; each call passes the code address first.
    Address,
}

/// A single function declaration inside an `extern "C"` block.
///
/// RFC 0010 Phase A. The body is absent — extern declarations have no
/// body. `is_unsafe` records the `unsafe fn` vs `safe fn` annotation;
/// `is_varargs` is set when `...` appears after the last concrete parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ExternFn {
    /// The `safe fn` / `unsafe fn` annotation, defaulting to `true` for a
    /// bare `fn` (see `Parser::parse_extern_fn`).
    ///
    /// deferred: INFORMATIONAL ONLY — this bit gates nothing. Its sole
    /// non-test reader is the pretty-printer (`src/fmt/printer.rs`), which
    /// echoes the keyword back out; no check, type-check, or lowering path
    /// consults it, and `Instr::ExternFnDecl` has no corresponding field, so
    /// the tag is dropped at the AST→IR boundary and never reaches mic@3 or
    /// MLIR. Calling an `unsafe fn` extern therefore requires nothing of the
    /// caller, and tagging a pointer-taking symbol `safe fn` asserts nothing
    /// the compiler verifies. Nor is enforcement a flip: the shipped std
    /// already carries 173 `safe fn` declarations that take or return raw
    /// pointers (95 in `std/llvm.mind`, 78 in `std/mlir.mind`), using `safe`
    /// to mean "pure query" rather than "pointer-free", so RFC 0010 §4.2's
    /// `safe fn` rule would have to be re-decided for those bindings first.
    /// Upgrade path: same as `TypeAnn::RawPtr` — an `unsafe { … }` block plus
    /// a context-tracking pass, after which `is_unsafe` becomes the predicate
    /// that pass tests. Pinned by
    /// `tests/extern_c_safety_tag_informational.rs`.
    pub is_unsafe: bool,
    pub name: String,
    pub params: Vec<Param>,
    pub ret_type: Option<TypeAnn>,
    pub is_varargs: bool,
    pub span: Span,
}
