// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Build cache key inputs outside the source tree (CACHE-V3).
//!
//! A cache key claims that a fresh compile of its inputs gives the stored
//! bytes. Environment switches that change the artifact are therefore key
//! entries: the link driver (`CC`), the float, integer-dot and native
//! optimisation switches, the runtime library folder and (with the MLIR
//! route) each environment variable clang reads. Unset is its own value. An
//! override that replaces a pinned input with files the key does not hash
//! (the std table, the std seed, the compiler seed) turns the cache off.

use std::path::Path;

/// Switches whose value changes the artifact, each read where the build uses it:
/// `CC` in `project::link_binary`, `MIND_FLOAT_REDUCE_FAST` in `eval::mlir_export`,
/// `MIND_INTDOT` in `mlir::gemm_tuning`, `MIND_NATIVE_OPT` in `opt::native_opt`,
/// `MIND_LIB_DIR` in `project::runtime_link`.
const SWITCHES: &[&str] = &[
    "CC",
    "MIND_FLOAT_REDUCE_FAST",
    "MIND_INTDOT",
    "MIND_NATIVE_OPT",
    "MIND_LIB_DIR",
];

/// Overrides that replace pinned inputs with files the key cannot see.
const CACHE_OFF: &[&str] = &["MIND_STDLIB_PATH", "MINDC_STD_DIR", "MINDC_NATIVE_ELF"];

/// One labelled entry per switch, or `None` (no cache) when an override is set.
pub(in crate::build) fn env_dep_entries() -> Option<Vec<String>> {
    if CACHE_OFF
        .iter()
        .any(|name| std::env::var_os(name).is_some())
    {
        return None;
    }
    let names = SWITCHES.iter();
    #[cfg(feature = "mlir-build")]
    let names = names.chain(crate::eval::mlir_build::CLANG_CACHE_ENV_VARS.iter());
    Some(names.map(|name| env_entry(name)).collect())
}

fn env_entry(name: &str) -> String {
    match std::env::var_os(name) {
        Some(value) => format!("env={name}={value:?}"),
        None => format!("env={name}!unset"),
    }
}

/// The canonical project root: an entry made for one project is not read in another.
pub(super) fn root_dep_entry(project_root: &Path) -> Option<String> {
    let root = project_root.canonicalize().ok()?;
    Some(format!("root={root:?}"))
}
