//! The compiler without the `nbtyen01` mark: a POSIX shell shim, so this part of
//! the shared harness is unix-only at file scope (`tests/harness_portability.rs`).
//! Its one user, `native_owner_lane_refusals.rs`, is unix-only too.

#![cfg(unix)]

// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use super::Project;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::OnceLock;

impl Project {
    /// Build through a compiler WITHOUT the `nbtyen01` mark: a shell shim that
    /// carries every older mark in a comment (the bridge reads the marks off
    /// the file bytes) and runs the committed compiler. Every refusal of an
    /// unmarked compiler must stand (seat ruling row 183, section 2.4).
    pub fn build_native_without_type_names(
        &self,
        entry_rel: &str,
    ) -> (i32, String, Option<Vec<u8>>) {
        self.build_with(entry_rel, "binary", without_type_names_compiler())
    }
}

/// The shim of `build_native_without_type_names`, written once per test binary.
fn without_type_names_compiler() -> PathBuf {
    static SHIM: OnceLock<PathBuf> = OnceLock::new();
    SHIM.get_or_init(|| {
        let root = tempfile::tempdir().expect("shim directory").keep();
        let shim = root.join("compiler-without-type-names.sh");
        let target = super::native_compiler();
        let mut bytes = format!("#!/bin/sh\nexec '{}'\n# ", target.display()).into_bytes();
        for mark in ["nbscope1", "nblane02", "nbextc01", "nbsext01", "nbprint1"] {
            bytes.extend_from_slice(b"\x48\xb8");
            bytes.extend_from_slice(mark.as_bytes());
            bytes.push(b' ');
        }
        bytes.push(b'\n');
        std::fs::write(&shim, bytes).expect("write shim");
        let mode = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(&shim, mode).expect("chmod shim");
        shim
    })
    .clone()
}
