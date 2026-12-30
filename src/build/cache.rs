// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0

//! RFC 0008 Phase F — incremental compilation cache for `mindc build`.
//!
//! ## Cache layout
//!
//! ```text
//! target/<target>/<optimize>/
//!   .cache/
//!     objects/
//!       <sha256-of-inputs>.o          # compiled object (opaque bytes)
//!     records/
//!       <sha256-of-inputs>.json       # source path, compile flags, one hash of the inputs
//!     kept/                           # native builds (`native_bridge/unchanged.rs`)
//!     manifest.json                   # source-path -> object-hash map
//! ```
//!
//! ## Key derivation
//!
//! The cache key is, under the key of this user (HMAC-SHA-256, `cache/key.rs`):
//!
//! ```text
//! HMAC(
//!   "mindc-cache-v4\n"
//!   "compiler=<version>+<binary-identity>\n"
//!   "edition=<year>\n"
//!   "target=<target-debug>\n"
//!   "optimize=<level-debug>\n"
//!   "deps=\n"
//!   <dep_hash_0>\n ... <dep_hash_n>\n   (sorted ascending)
//!   "source=\n"
//!   <source_bytes>
//! )
//! ```
//!
//! The `mindc-cache-v4\n` prefix is the **cache format version**. Bumping it
//! globally invalidates all on-disk cache entries (intentional for breaking
//! changes to lowering or codegen output format). It was bumped v1->v2 when the
//! compiler key gained the binary-identity fingerprint (issue #96): a version
//! string alone (`CARGO_PKG_VERSION`) does not change between dev rebuilds of
//! `mindc` at the same version, so a cache keyed only on it silently served a
//! stale `.so` after a compiler change.
//!
//! `compiler=<version>+<binary-identity>` invalidates per mindc release AND per
//! rebuilt `mindc` binary: the fingerprint is the content of the running
//! compiler -- see [`compiler_identity_string`] -- so the key changes with each
//! byte even when `CARGO_PKG_VERSION` is unchanged. The toolchain binaries
//! (`clang` / `mlir-opt` / `mlir-translate`) contribute their own identity via
//! labelled `toolchain=...` dep-hash entries, so a toolchain swap also
//! invalidates the cache.
//!
//! ## Concurrency
//!
//! The outer project build transaction serializes cache probes and publication
//! with compilation and linking. Object files and `manifest.json` additionally
//! use write-to-temp-then-rename, so an interrupted publisher does not expose a
//! partial file. The concurrent-build test verifies the complete transaction,
//! including the manifest edits that select an explicit entry.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::project::{BuildTarget, OptimizeLevel};

mod build_id;
mod cache_auth;
mod cache_integrity;
mod clean;
mod compiler_identity;
mod key;
mod manifest;
#[cfg(feature = "std-surface")]
mod own_record;
mod sha;

#[cfg(test)]
mod cache_auth_tests;
#[cfg(test)]
mod cache_integrity_tests;
#[cfg(all(test, unix))]
mod clean_tests;

pub(crate) use cache_auth::user_key;
#[cfg(feature = "std-surface")]
pub(crate) use cache_auth::{random_key, same_mac, sidecar_mac};
pub use cache_integrity::{CacheInputInventory, CacheKeyMaterial};
use cache_integrity::{artifact_matches, encode_sidecar, is_cache_key, parse_sidecar};
pub(crate) use clean::remove_old_records;
pub use clean::{clean_all_caches, clean_cache};
pub use compiler_identity::compiler_identity_string;
#[cfg(feature = "std-surface")]
pub(crate) use compiler_identity::running_content;
pub use key::{module_cache_key, module_cache_key_material};
pub(super) use manifest::update_manifest;
pub use manifest::{BuildManifest, manifest_path};
#[cfg(feature = "std-surface")]
pub(crate) use sha::hex;
pub(crate) use sha::sha256_hex;

/// Cache format version. v3 (CACHE-V3): the key holds the build switches of the
/// environment, the link driver and the canonical root; each sidecar carries an HMAC.
/// v4: `mindc` counts by its content, a record holds one hash in the place of the inputs, and that
/// hash and the key itself are under the key of the user.
pub(crate) const KEY_FORMAT: &str = "mindc-cache-v4";

// ---------------------------------------------------------------------------
// Object cache paths
// ---------------------------------------------------------------------------

/// Compute the root of the build cache for a given target + optimize profile.
///
/// Layout: `<project_root>/target/<target>/<optimize>/.cache/`
pub fn cache_root(project_root: &Path, target: BuildTarget, optimize: OptimizeLevel) -> PathBuf {
    project_root
        .join("target")
        .join(target.as_str())
        .join(optimize.as_str())
        .join(".cache")
}

/// Path to the compiled object for the given cache key.
pub fn object_path(cache_root: &Path, key: &str) -> PathBuf {
    cache_root.join("objects").join(format!("{}.o", key))
}

/// Path to the sidecar metadata JSON for the given cache key. The records up to v3 are in `meta`
/// (see `remove_old_records`).
pub fn meta_path(cache_root: &Path, key: &str) -> PathBuf {
    cache_root.join("records").join(format!("{}.json", key))
}

// ---------------------------------------------------------------------------
// Sidecar metadata (stored alongside each object for --verbose cache-hit info)
// ---------------------------------------------------------------------------

/// JSON sidecar written next to each cached object.
///
/// Contains enough context to explain a cache hit in `--verbose` mode and to
/// let `mindc clean --cache` reason about what it is removing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectMeta {
    /// The source file that produced this object (relative to project root).
    pub source_path: String,
    /// The cache key that names this entry.
    pub cache_key: String,
    /// Backend target used to compile this object.
    pub target: String,
    /// Optimisation level.
    pub optimize: String,
    /// Combined compiler identity: `"<CARGO_PKG_VERSION>+<binary-identity>"`.
    pub compiler_version: String,
    /// The compiler binary-identity fingerprint alone (version|size|hash of
    /// its content) — the `<binary-identity>` half of `compiler_version`. Recorded
    /// so `--verbose` / `mindc clean --cache` can explain a fingerprint-driven
    /// invalidation (issue #96). See [`compiler_identity_string`].
    pub compiler_fingerprint: String,
    /// One hash over the entries that were mixed into the key.
    pub dep_hashes: Vec<String>,
    /// Exact canonical inventory produced while deriving `cache_key`.
    pub input_inventory: CacheInputInventory,
}

// ---------------------------------------------------------------------------
// Cache probe + write
// ---------------------------------------------------------------------------

/// Result of a cache probe for one module.
#[derive(Debug)]
pub enum CacheProbe {
    /// Cache hit: these bytes were read once and verified against the sidecar.
    Hit { key: String, object_bytes: Vec<u8> },
    /// Cache miss: nothing in cache for this key.
    Miss { key: String },
}

/// Probe the object cache for a module.
///
/// Returns `Hit` only after parsing the sidecar and verifying its key, input inventory against
/// freshly derived `material`, artifact length, and artifact digest. The returned bytes are the
/// bytes that were verified, closing a check-then-reopen race at restore time.
pub fn probe(cache_root: &Path, material: &CacheKeyMaterial) -> CacheProbe {
    let key = material.key();
    let miss = || CacheProbe::Miss {
        key: key.to_string(),
    };
    if !is_cache_key(key) {
        return miss();
    }
    let obj = object_path(cache_root, key);
    let meta = meta_path(cache_root, key);

    let Ok(meta_bytes) = fs::read(meta) else {
        return miss();
    };
    let Some(stored) = parse_sidecar(&meta_bytes, material) else {
        return miss();
    };
    let Ok(object_bytes) = fs::read(obj) else {
        return miss();
    };
    if !artifact_matches(&stored, &object_bytes) {
        return miss();
    }
    CacheProbe::Hit {
        key: key.to_string(),
        object_bytes,
    }
}

/// Write a compiled object and its sidecar metadata into the cache.
///
/// Uses atomic rename to avoid partial writes observed by concurrent processes.
pub fn write_object(
    cache_root: &Path,
    material: &CacheKeyMaterial,
    object_bytes: &[u8],
    meta: &ObjectMeta,
) -> Result<()> {
    // Validate and serialize before changing the object. An invalid sidecar
    // cannot clobber a previously valid entry under the same key.
    let meta_json = encode_sidecar(material, object_bytes, meta)?;
    let key = material.key();
    // Ensure subdirectories exist.
    let obj_dir = cache_root.join("objects");
    let meta_dir = cache_root.join("records");
    // Plain folders only: a link at `objects/` or `records/` (a cloned `target/`
    // can carry one) would redirect every cache write below.
    super::atomic_publish::create_plain_dir(&obj_dir)?;
    super::atomic_publish::create_plain_dir(&meta_dir)?;

    // Write object via atomic rename.
    let obj_path = object_path(cache_root, key);
    atomic_write(&obj_path, object_bytes)
        .with_context(|| format!("write object {}", obj_path.display()))?;

    // Publish metadata last. Any reader interleaving between these renames sees
    // a digest mismatch and treats the pair as a miss.
    let meta_p = meta_path(cache_root, key);
    super::atomic_publish::publish_bytes(&meta_p, &meta_json, Some(0o600), true)
        .with_context(|| format!("write meta {}", meta_p.display()))?;

    Ok(())
}

/// Restore the exact byte slice returned by [`probe`] without reopening the cache.
pub(crate) fn restore_object(dest: &Path, object_bytes: &[u8]) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    atomic_write(dest, object_bytes)
}

// ---------------------------------------------------------------------------
// Cache invalidation result (per-module build decision)
// ---------------------------------------------------------------------------

/// The decision made for one module during a build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BuildDecision {
    /// Reuse the cached object; no compile step needed.
    CacheHit,
    /// Compile fresh; cache was empty or `--no-cache` was passed.
    CacheMiss,
}

// ---------------------------------------------------------------------------
// Internal: atomic write via temp-then-rename
// ---------------------------------------------------------------------------

/// Write `data` to `dest` atomically using a sibling `.tmp` file + rename.
///
/// On POSIX, `rename(2)` is atomic at the filesystem level, so a concurrent
/// reader either sees the old file or the new file — never a half-written one.
fn atomic_write(dest: &Path, data: &[u8]) -> Result<()> {
    super::atomic_publish::write_atomic(dest, data)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{BuildTarget, OptimizeLevel};

    #[test]
    fn cache_key_is_64_hex_chars() {
        let key = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        assert_eq!(key.len(), 64);
        assert!(key.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn cache_key_differs_on_source_change() {
        let k1 = module_cache_key(
            b"fn main() -> i64 { 1 }",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() -> i64 { 2 }",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        assert_ne!(k1, k2);
    }

    #[test]
    fn cache_key_differs_on_target_change() {
        let k1 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cerebras,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        assert_ne!(k1, k2);
    }

    #[test]
    fn cache_key_differs_on_optimize_change() {
        let k1 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Release,
            &[],
            "0.6.8",
            2024,
        );
        assert_ne!(k1, k2);
    }

    #[test]
    fn cache_key_differs_on_compiler_version_change() {
        let k1 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.9",
            2024,
        );
        assert_ne!(k1, k2);
    }

    #[test]
    fn cache_key_differs_on_compiler_fingerprint_change() {
        // Same semver, but a different binary identity (mtime component) — the
        // exact issue #96 case a bare `CARGO_PKG_VERSION` key missed.
        let k1 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8+/opt/mindc|5600000|111111111|0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8+/opt/mindc|5600000|222222222|0.6.8",
            2024,
        );
        assert_ne!(
            k1, k2,
            "same version but different binary fingerprint must key differently"
        );
    }

    #[test]
    fn compiler_identity_present_for_existing_none_for_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("mindc-fake");
        std::fs::write(&exe, b"binary-v1").unwrap();
        let id = compiler_identity_string(&exe).expect("identity for existing file");
        assert!(id.contains('|'), "identity must be pipe-joined: {id}");
        assert!(
            compiler_identity_string(&tmp.path().join("does-not-exist")).is_none(),
            "missing binary must fail closed (None), never a sentinel"
        );
    }

    #[test]
    fn compiler_identity_is_the_content_and_not_the_time() {
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("mindc-fake");
        std::fs::write(&exe, b"binary-v1").unwrap();
        let id1 = compiler_identity_string(&exe).unwrap();
        let f = std::fs::File::options().write(true).open(&exe).unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(300))
            .unwrap();
        drop(f);
        assert_eq!(compiler_identity_string(&exe).unwrap(), id1, "another time");
        let time = std::fs::metadata(&exe).unwrap().modified().unwrap();
        std::fs::write(&exe, b"binary-v2").unwrap();
        let f = std::fs::File::options().write(true).open(&exe).unwrap();
        f.set_modified(time).unwrap();
        drop(f);
        let id2 = compiler_identity_string(&exe).unwrap();
        assert_ne!(
            id1, id2,
            "other bytes with the size and the time of the first"
        );
    }

    #[test]
    fn cache_key_dep_order_independent() {
        let k1 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &["aaaa".to_string(), "bbbb".to_string()],
            "0.6.8",
            2024,
        );
        let k2 = module_cache_key(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &["bbbb".to_string(), "aaaa".to_string()],
            "0.6.8",
            2024,
        );
        assert_eq!(k1, k2, "dep order must not affect cache key");
    }

    #[test]
    fn probe_returns_miss_when_empty() {
        let tmp = tempfile::tempdir().unwrap();
        let material = module_cache_key_material(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8+/x|1|2|0.6.8",
            2024,
        );
        let result = probe(tmp.path(), &material);
        assert!(matches!(result, CacheProbe::Miss { .. }));
    }

    #[test]
    fn write_then_probe_returns_hit() {
        let tmp = tempfile::tempdir().unwrap();
        let material = module_cache_key_material(
            b"fn main() {}",
            BuildTarget::Cpu,
            OptimizeLevel::Debug,
            &[],
            "0.6.8+/x|1|2|0.6.8",
            2024,
        );
        let key = &material.key;
        let meta = ObjectMeta {
            source_path: "src/main.mind".to_string(),
            cache_key: key.to_string(),
            target: "Cpu".to_string(),
            optimize: "Debug".to_string(),
            compiler_version: "0.6.8+/x|1|2|0.6.8".to_string(),
            compiler_fingerprint: "/x|1|2|0.6.8".to_string(),
            dep_hashes: vec![],
            input_inventory: material.input_inventory.clone(),
        };
        write_object(tmp.path(), &material, b"\x7fELF", &meta).unwrap();
        assert!(matches!(
            probe(tmp.path(), &material),
            CacheProbe::Hit { .. }
        ));
    }

    #[test]
    fn build_manifest_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let mut manifest = BuildManifest::default();
        manifest
            .entries
            .insert("src/main.mind".to_string(), "aabb".to_string());
        let path = tmp.path().join("manifest.json");
        manifest.save(&path).unwrap();
        let loaded = BuildManifest::load(&path).unwrap();
        assert_eq!(
            loaded.entries.get("src/main.mind").map(|s| s.as_str()),
            Some("aabb")
        );
    }

    #[test]
    fn clean_cache_removes_dot_cache() {
        let tmp = tempfile::tempdir().unwrap();
        let root = cache_root(tmp.path(), BuildTarget::Cpu, OptimizeLevel::Debug);
        fs::create_dir_all(root.join("objects")).unwrap();
        fs::write(root.join("objects/test.o"), b"data").unwrap();
        assert!(root.exists());
        clean_cache(tmp.path(), BuildTarget::Cpu, OptimizeLevel::Debug).unwrap();
        assert!(!root.exists());
    }
}
