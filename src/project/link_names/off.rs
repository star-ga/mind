// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `link_names` of a compiler that builds no native object: no name is contested.

#[cfg(feature = "std-surface")]
use crate::ast::TypeAnn;
use crate::ast::{Module, Span};

#[cfg(feature = "cross-module-imports")]
#[derive(Default)]
pub(crate) struct Unit;

#[cfg(feature = "cross-module-imports")]
impl Unit {
    pub(crate) fn open() -> Self {
        Self
    }

    pub(crate) fn is(&self, _other: &Self) -> bool {
        true
    }
}

/// Without the objects of a build no route has another answer than the module table.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn open_for_check(
    _files: &[(String, &str)],
    _asked: bool,
) -> Option<super::LinkedUnitScope> {
    None
}

pub(crate) struct FileScope;

impl FileScope {
    pub(crate) fn install(_module: &Module) -> Self {
        Self
    }
}

pub(crate) fn hides_private(_name: &str, _imported: impl Fn(&str) -> bool) -> bool {
    false
}

#[cfg(feature = "cross-module-imports")]
pub(crate) fn meant(_name: &str) -> Option<String> {
    None
}

#[cfg(feature = "cross-module-imports")]
type Declared = (Vec<crate::ast::TypeAnn>, Option<crate::ast::TypeAnn>);

#[cfg(feature = "cross-module-imports")]
pub(crate) fn differing(_name: &str, _span: Span) -> Option<(String, Declared)> {
    None
}

pub(crate) fn program_calls(
    _module: &Module,
    _source: &std::path::Path,
) -> std::collections::BTreeMap<String, std::collections::BTreeSet<String>> {
    Default::default()
}

pub(crate) fn runtime_call(name: String) -> String {
    name
}

pub(crate) fn std_objects_yield(mlir: String) -> String {
    mlir
}

pub(crate) fn call(name: String, _callee: &str, _span: Span) -> String {
    name
}

#[cfg(feature = "std-surface")]
pub(crate) fn method_call(name: String, _of_type: &str) -> String {
    name
}

#[cfg(feature = "std-surface")]
type Signature = (Vec<TypeAnn>, Option<TypeAnn>);

#[cfg(feature = "std-surface")]
pub(crate) fn declared(_callee: &str, _span: Span) -> Option<(String, Signature)> {
    None
}

#[cfg(feature = "std-surface")]
pub(crate) fn contested_fns() -> Vec<(String, String, Signature)> {
    Vec::new()
}
