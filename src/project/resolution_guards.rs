// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The guards that end the resolution state of one project build.

/// Resolution state installed for one manifest cdylib build. The module-table
/// guard restores any outer table; the enum registry has no nested restore API,
/// so the cdylib path follows the whole-project compiler's clear-on-drop rule.
#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
pub(super) struct CdylibResolutionGuard {
    pub(super) _table_guard: super::single_file_scope::ProjectTableGuard,
}

#[cfg(all(feature = "cross-module-imports", feature = "mlir-build"))]
impl Drop for CdylibResolutionGuard {
    fn drop(&mut self) {
        crate::ir::clear_global_enums();
    }
}

/// RAII teardown for the whole-project resolution state (the `cm` project table,
/// global enums, and PROJECT_CONSTS) seeded before the per-file compile loop.
/// Scoped restoration on `Drop` makes teardown unconditional on every return path —
/// including the early `Err` the E2002 fail-closed in `compile_single_source`
/// makes common — so a failed project build cannot leak seeded state onto the
/// thread and perturb a subsequent same-thread compile.
#[cfg(feature = "cross-module-imports")]
pub(super) struct ProjectResolutionGuard {
    pub(super) _table_guard: super::single_file_scope::ProjectTableGuard,
}

#[cfg(feature = "cross-module-imports")]
impl Drop for ProjectResolutionGuard {
    fn drop(&mut self) {
        crate::ir::clear_global_enums();
        crate::ir::clear_project_consts();
    }
}
