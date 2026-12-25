// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Cached return metadata for the bundled pure-MIND standard library.

use std::sync::OnceLock;

use crate::project::stdlib::{
    STDLIB_MIND_SOURCES, declared_std_module, imported_std_extras, is_loaded,
};

/// One bundled fn's `(name, param types, return type)`.
pub(crate) type StdSignature = (
    String,
    Vec<crate::ast::TypeAnn>,
    Option<crate::ast::TypeAnn>,
);

const STDLIB_COUNT: usize = STDLIB_MIND_SOURCES.len();

/// The single-file resolver exposes bundled std names through its cached
/// name-only surface, but it deliberately has no active project module table.
/// Keep the return metadata on parsed declarations so an unannotated
/// `let s = string_push_byte(...);` can retain String ownership for a later
/// method call. Under `cross-module-imports`, the existing `ExportedFn`
/// collector supplies the declarations; the std-surface-only build walks the
/// same parsed `FnDef`s because its module table is cfg-gated off.
///
/// Only the std modules `program` loads contribute (the implicit set plus
/// what it imports), in table order. Each module's signatures are parsed once
/// per process, so an import-free compile never parses a module it cannot
/// call.
pub(crate) fn bundled_std_fn_signatures(
    program: &crate::ast::Module,
) -> impl Iterator<Item = &'static StdSignature> {
    std_fn_signatures(imported_std_extras(program))
}

/// The same for a program that imports the std modules `extras`.
pub(crate) fn std_fn_signatures(
    extras: std::collections::BTreeSet<&'static str>,
) -> impl Iterator<Item = &'static StdSignature> {
    STDLIB_MIND_SOURCES
        .iter()
        .enumerate()
        .filter(move |(_, (path, _))| is_loaded(path, &extras))
        .flat_map(|(index, (path, _))| module_signatures(index, path).iter())
}

/// The bundled `std.vec` or `std.map`, when it declares a function `name` with these parameters
/// and this result.
pub(crate) fn std_owner(
    name: &str,
    params: &[crate::ast::TypeAnn],
    ret: &Option<crate::ast::TypeAnn>,
) -> Option<&'static str> {
    let modules = STDLIB_MIND_SOURCES.iter().enumerate();
    let mut collections = modules.filter(|(_, (path, _))| matches!(*path, "std.vec" | "std.map"));
    let found = collections.find(|(at, (path, _))| {
        let mut declared = module_signatures(*at, path).iter();
        declared.any(|(known, p, r)| known == name && p == params && r == ret)
    });
    found.map(|(_, (path, _))| *path)
}

/// The signatures bundled module `path` (at table position `index`) declares.
fn module_signatures(index: usize, path: &str) -> &'static [StdSignature] {
    static CACHE: [OnceLock<Vec<StdSignature>>; STDLIB_COUNT] =
        [const { OnceLock::new() }; STDLIB_COUNT];
    CACHE[index].get_or_init(|| {
        let mut out = Vec::new();
        let Some(module) = declared_std_module(path) else {
            return out;
        };
        #[cfg(feature = "cross-module-imports")]
        out.extend(
            crate::project::module_table::collect_module_exports(path, &module)
                .exported_fns
                .into_iter()
                .map(|f| (f.name, f.param_types, f.ret_type)),
        );
        #[cfg(not(feature = "cross-module-imports"))]
        collect_std_fn_signatures(&module.items, &mut out);
        out
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn collect_std_fn_signatures(items: &[crate::ast::Node], out: &mut Vec<StdSignature>) {
    for item in items {
        match item {
            crate::ast::Node::FnDef(fd, _) => out.push((
                fd.name.clone(),
                fd.params.iter().map(|param| param.ty.clone()).collect(),
                fd.ret_type.clone(),
            )),
            crate::ast::Node::Block { stmts, .. } => collect_std_fn_signatures(stmts, out),
            _ => {}
        }
    }
}

#[cfg(all(test, feature = "cross-module-imports"))]
mod tests {
    use super::*;

    /// The signatures read without the bodies are those of the parsed module.
    #[test]
    fn the_signatures_of_std_without_bodies_are_those_of_the_parse() {
        let mut compared = 0;
        for (index, (path, source)) in STDLIB_MIND_SOURCES.iter().enumerate() {
            let module = crate::parser::parse(source).expect("a module of std parses");
            let exports = crate::project::module_table::collect_module_exports(path, &module);
            let parsed: Vec<StdSignature> = exports
                .exported_fns
                .into_iter()
                .map(|f| (f.name, f.param_types, f.ret_type))
                .collect();
            assert_eq!(module_signatures(index, path), parsed, "{path}");
            compared += parsed.len();
        }
        assert!(compared > 1000, "{compared} signatures compared");
    }
}
