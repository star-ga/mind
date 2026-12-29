// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The definitions and declarations of the seed by name. Moved out of `seed.rs`: a pure move.

use crate::ast::{self, CallConv, ExternFn, FnDefData, Node, Span};
use std::collections::{BTreeMap, BTreeSet};

/// One seed definition: its module, whether that module makes it public, the
/// definition and its span in the module's own text.
#[derive(Clone, Copy)]
pub(super) struct SeedFn<'s> {
    pub(super) module: usize,
    pub(super) public: bool,
    pub(super) def: &'s FnDefData,
    pub(super) span: Span,
}

/// Every seed definition by name.
pub(super) fn index<'s>(
    modules: impl Iterator<Item = &'s ast::Module>,
) -> BTreeMap<&'s str, Vec<SeedFn<'s>>> {
    let mut out: BTreeMap<&str, Vec<SeedFn>> = BTreeMap::new();
    for (module, parsed) in modules.enumerate() {
        let mut exported = BTreeSet::new();
        for item in &parsed.items {
            if let Node::Export { names, .. } = item {
                exported.extend(names.iter().map(String::as_str));
            }
        }
        for item in &parsed.items {
            if let Node::FnDef(def, span) = item {
                let public = def.is_pub || exported.contains(def.name.as_str());
                let (def, span) = (&**def, *span);
                out.entry(def.name.as_str()).or_default().push(SeedFn {
                    module,
                    public,
                    def,
                    span,
                });
            }
        }
    }
    out
}

/// One seed `extern "C"` declaration: its module, callconv and block offset.
#[derive(Clone, Copy)]
pub(super) struct SeedExtern<'s> {
    pub(super) module: usize,
    pub(super) callconv: CallConv,
    pub(super) decl: &'s ExternFn,
    pub(super) at: usize,
}

/// Every seed `extern "C"` declaration by name, in blob order.
pub(super) fn extern_index<'s>(
    modules: impl Iterator<Item = &'s ast::Module>,
) -> BTreeMap<&'s str, Vec<SeedExtern<'s>>> {
    let mut out: BTreeMap<&str, Vec<SeedExtern>> = BTreeMap::new();
    for (module, parsed) in modules.enumerate() {
        for item in &parsed.items {
            // Route A binds base declarations only: a `bind` block is no seed declaration.
            if let Node::ExternBlock {
                callconv,
                binding: ast::ExternBinding::Base,
                fns,
                span,
            } = item
            {
                for decl in fns {
                    out.entry(decl.name.as_str()).or_default().push(SeedExtern {
                        module,
                        callconv: *callconv,
                        decl,
                        at: span.start(),
                    });
                }
            }
        }
    }
    out
}

pub(super) fn calls(nodes: &[Node], out: &mut BTreeSet<String>) {
    for node in nodes {
        crate::type_checker::nerve_walk::walk(node, &mut |n| {
            if let Node::Call { callee, .. } = n {
                out.insert(callee.clone());
            }
        });
    }
}
