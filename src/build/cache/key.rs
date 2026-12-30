// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");

//! The key of a cache entry and the inventory of its inputs.
//!
//! The entries of a key hold values of variables. The key names files of the project, and the
//! inventory stands in one, so both are hashes under the key of this user: with a plain hash, each
//! reader of the project could try the few values that `MIND_INTDOT` has. A user with no key has no
//! cache (`source_key` asks first); the hash is then under an empty key and names no file.

use super::cache_auth::{sidecar_mac, user_key};
use super::{CacheInputInventory, CacheKeyMaterial, KEY_FORMAT, sha256_hex};
use crate::project::{BuildTarget, OptimizeLevel};

/// Derive the cache key for one compiled module.
///
/// The key is a hash under the key of this user, 64 hex digits, over:
/// - `source_bytes`   — exact byte content of the source file
/// - `target`         — backend target (cpu / cerebras / …)
/// - `optimize`       — optimisation level (debug / release / size)
/// - `dep_hashes`     — sorted slice of dependency object hashes (may be empty)
/// - `compiler_version` — semver string from `CARGO_PKG_VERSION`
/// - `edition`        — language edition year (e.g. 2024)
///
/// The input is a deterministic byte sequence with labelled sections
/// so that any change to any input changes the key.
pub fn module_cache_key(
    source_bytes: &[u8],
    target: BuildTarget,
    optimize: OptimizeLevel,
    dep_hashes: &[String],
    compiler_version: &str,
    edition: u32,
) -> String {
    module_cache_key_material(
        source_bytes,
        target,
        optimize,
        dep_hashes,
        compiler_version,
        edition,
    )
    .key
}

/// Derive a cache key together with the exact canonical input inventory.
pub fn module_cache_key_material(
    source_bytes: &[u8],
    target: BuildTarget,
    optimize: OptimizeLevel,
    dep_hashes: &[String],
    compiler_version: &str,
    edition: u32,
) -> CacheKeyMaterial {
    let mut data: Vec<u8> = Vec::with_capacity(256 + source_bytes.len());

    // Format version prefix — bump this string to invalidate all caches.
    data.extend_from_slice(KEY_FORMAT.as_bytes());
    data.push(b'\n');

    // Compiler version — different mindc releases may produce different objects.
    data.extend_from_slice(format!("compiler={}\n", compiler_version).as_bytes());

    // Edition — different language editions have different semantics.
    data.extend_from_slice(format!("edition={}\n", edition).as_bytes());

    // Target — cpu and cerebras objects are not interchangeable.
    data.extend_from_slice(format!("target={:?}\n", target).as_bytes());

    // Optimize — debug and release objects differ in codegen.
    data.extend_from_slice(format!("optimize={:?}\n", optimize).as_bytes());

    // Dependency hashes — sorted so order of declaration doesn't matter.
    data.extend_from_slice(b"deps=\n");
    let mut sorted_deps = dep_hashes.to_vec();
    sorted_deps.sort();
    for h in &sorted_deps {
        data.extend_from_slice(h.as_bytes());
        data.push(b'\n');
    }

    // Source bytes — must come last so that the other fields act as a header.
    data.extend_from_slice(b"source=\n");
    data.extend_from_slice(source_bytes);

    let user = user_key(true).unwrap_or_default();
    CacheKeyMaterial {
        key: sidecar_mac(&user, &[b"key", &data]),
        input_inventory: CacheInputInventory {
            key_format: KEY_FORMAT.to_string(),
            compiler_version: compiler_version.to_string(),
            edition,
            target: format!("{target:?}"),
            optimize: format!("{optimize:?}"),
            dependencies: one_hash(&user, &sorted_deps),
            source_sha256: sha256_hex(source_bytes),
        },
    }
}

/// One hash in the place of the entries: they hold values of variables, which no record tells.
fn one_hash(user: &[u8; 32], entries: &[String]) -> Vec<String> {
    let fields = entries.iter().map(String::as_bytes);
    let fields: Vec<&[u8]> = std::iter::once(&b"inputs"[..]).chain(fields).collect();
    let hash = (!entries.is_empty()).then(|| sidecar_mac(user, &fields));
    hash.into_iter().collect()
}
