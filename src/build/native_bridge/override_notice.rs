// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The notice for an override of a pinned native-build input (OVERRIDE-HOOKS).
//!
//! `MINDC_NATIVE_ELF` replaces the compiler seed and `MINDC_STD_DIR` the std
//! seed. Both are supported overrides, and neither is checked against a pin,
//! so each use prints one line with the path and the SHA-256 of what it
//! supplies. A build log then shows which compiler and std made the artifact.

use std::path::Path;
use std::sync::{Mutex, PoisonError};

static SHOWN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Print the notice of `var` once per process.
pub(super) fn notice(var: &'static str, what: &str, path: &Path, bytes: &[u8]) {
    if is_new(var) {
        tell(var, line(var, what, path, bytes));
    }
}

/// No notice of `var` was printed yet.
pub(super) fn is_new(var: &str) -> bool {
    !(SHOWN.lock().unwrap_or_else(PoisonError::into_inner)).contains(&var)
}

/// Print the `line` of `var`, when none was printed before.
pub(in crate::build::native_bridge) fn tell(var: &'static str, line: String) {
    let mut shown = SHOWN.lock().unwrap_or_else(PoisonError::into_inner);
    if !shown.contains(&var) {
        shown.push(var);
        eprintln!("{line}");
    }
}

pub(super) fn line(var: &str, what: &str, path: &Path, bytes: &[u8]) -> String {
    format!(
        "warning[backend-native]: {var} replaces the pinned {what}: {} (sha256 {})",
        path.display(),
        super::sha256_hex(bytes)
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_line_names_the_variable_the_path_and_the_digest() {
        let line = super::line("MINDC_STD_DIR", "std seed", "/s".as_ref(), b"abc");
        assert_eq!(
            line,
            "warning[backend-native]: MINDC_STD_DIR replaces the pinned std seed: /s \
             (sha256 ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad)"
        );
    }
}
