// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The C wrappers of a file that is linked beside the entry.

use crate::pipeline::CompileProducts;

/// `products`, with a wrapper only for the own functions of a file that is not the `entry`. The
/// names of `manifest` are of the program, and a name that the file gives on from an import has its
/// wrapper where the function is. A name that nobody has stays, and the wrappers refuse it.
#[cfg(all(feature = "ffi-c-user", feature = "cross-module-imports"))]
pub(super) fn own(
    mut products: CompileProducts,
    entry: bool,
    manifest: &[String],
) -> CompileProducts {
    use crate::ir::Instr;
    use crate::project::active_module_table::{imported_name, visible_externs};
    if entry {
        return products;
    }
    let here = crate::qualified_enums::current_module_path();
    let externs = visible_externs(here.as_deref());
    let ir = &mut products.ir;
    let instrs = &ir.instrs;
    ir.exports.retain(|name| {
        let own = instrs.iter().any(|instr| match instr {
            Instr::FnDef { name: of, .. } => of.rsplit('.').next() == Some(name),
            Instr::ExternFnDecl { name: of, .. } => of == name,
            _ => false,
        });
        let foreign = externs.iter().any(|e| e.name == *name);
        let given_on = imported_name(here.as_deref(), name) && !foreign;
        own || !manifest.contains(name) && !given_on
    });
    products
}

/// Without the wrappers nothing asks for the names.
#[cfg(not(all(feature = "ffi-c-user", feature = "cross-module-imports")))]
pub(super) fn own(products: CompileProducts, _: bool, _: &[String]) -> CompileProducts {
    products
}
