// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");

//! The manifest of one profile of the build cache: which entry each source file has.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::build::atomic_publish::{create_plain_dir, write_atomic};

/// Path to the per-profile manifest.
pub fn manifest_path(cache_root: &Path) -> PathBuf {
    cache_root.join("manifest.json")
}

/// The per-profile `manifest.json`: maps every source file path to its current cached object hash.
/// Used by `mindc clean --cache` and for cache-hit reporting.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct BuildManifest {
    /// Keys: source path relative to project root (POSIX slashes).
    /// Values: the cache key (SHA-256 hex) for the most recently produced object.
    #[serde(default)]
    pub entries: std::collections::BTreeMap<String, String>,
}

impl BuildManifest {
    pub fn load(path: &Path) -> Result<Self> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path)
            .with_context(|| format!("read manifest {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parse manifest {}", path.display()))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            create_plain_dir(parent)?;
        }
        let json = serde_json::to_string_pretty(self).context("serialise manifest")?;
        write_atomic(path, json.as_bytes())
    }
}

/// Update `manifest.json` to record `source_path -> cache_key`.
pub(in crate::build) fn update_manifest(
    c_root: &Path,
    entry_rel: &str,
    cache_key: &str,
    verbose: bool,
) {
    let mpath = manifest_path(c_root);
    let mut manifest = BuildManifest::load(&mpath).unwrap_or_default();
    manifest
        .entries
        .insert(entry_rel.to_string(), cache_key.to_string());
    if let Err(e) = manifest.save(&mpath) {
        if verbose {
            eprintln!("   [CACHE] manifest write failed: {e}");
        }
    }
}
