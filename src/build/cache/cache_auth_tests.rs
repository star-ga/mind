// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A cache entry is accepted only when this user's compiler wrote it: digests
//! that sit next to the object in the same folder prove nothing.

use super::{
    CacheProbe, ObjectMeta, meta_path, module_cache_key_material, object_path, probe, sha256_hex,
    write_object,
};
use crate::project::{BuildTarget, OptimizeLevel};
use serde_json::Value;
use std::fs;

fn populated() -> (tempfile::TempDir, super::CacheKeyMaterial) {
    let tmp = tempfile::tempdir().unwrap();
    let material = module_cache_key_material(
        b"fn main() -> i64 { return 7; }",
        BuildTarget::Cpu,
        OptimizeLevel::Debug,
        &[],
        "0.10.6+/mindc|1|2|0.10.6",
        2024,
    );
    let meta = ObjectMeta {
        source_path: "src/main.mind".to_string(),
        cache_key: material.key.clone(),
        target: "Cpu".to_string(),
        optimize: "Debug".to_string(),
        compiler_version: "0.10.6+/mindc|1|2|0.10.6".to_string(),
        compiler_fingerprint: "/mindc|1|2|0.10.6".to_string(),
        dep_hashes: vec![],
        input_inventory: material.input_inventory.clone(),
        warnings: None,
    };
    write_object(tmp.path(), &material, b"\x7fELF honest", &meta).unwrap();
    (tmp, material)
}

#[test]
fn an_entry_with_planted_bytes_and_matching_digests_is_a_miss() {
    let (tmp, material) = populated();
    assert!(
        matches!(probe(tmp.path(), &material), CacheProbe::Hit { .. }),
        "control: the honest entry must hit"
    );
    let planted = b"\x7fELF planted";
    fs::write(object_path(tmp.path(), &material.key), planted).unwrap();
    let meta = meta_path(tmp.path(), &material.key);
    let mut value: Value = serde_json::from_slice(&fs::read(&meta).unwrap()).unwrap();
    value["artifact_size"] = planted.len().into();
    value["artifact_sha256"] = sha256_hex(planted).into();
    fs::write(&meta, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
    assert!(
        matches!(probe(tmp.path(), &material), CacheProbe::Miss { .. }),
        "a planted object with recomputed digests was served"
    );
}

#[test]
fn an_entry_copied_into_another_cache_still_hits_for_the_same_user() {
    let (tmp, material) = populated();
    let other = tempfile::tempdir().unwrap();
    for sub in ["objects", "records"] {
        fs::create_dir_all(other.path().join(sub)).unwrap();
    }
    fs::copy(
        object_path(tmp.path(), &material.key),
        object_path(other.path(), &material.key),
    )
    .unwrap();
    fs::copy(
        meta_path(tmp.path(), &material.key),
        meta_path(other.path(), &material.key),
    )
    .unwrap();
    assert!(matches!(
        probe(other.path(), &material),
        CacheProbe::Hit { .. }
    ));
}

#[cfg(unix)]
#[test]
fn the_key_file_is_private_and_made_once() {
    use super::cache_auth::{load, load_or_create};
    use std::os::unix::fs::{PermissionsExt, symlink};
    let td = tempfile::tempdir().unwrap();
    let dir = td.path().join("mind");
    let key = load_or_create(&dir).unwrap();
    let path = dir.join("build-cache.key");
    let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    assert_eq!(
        load_or_create(&dir).unwrap(),
        key,
        "a second call made a new key"
    );
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(load(&path).is_err(), "a key others can read was accepted");
    let link = td.path().join("link.key");
    symlink(&path, &link).unwrap();
    assert!(load(&link).is_err(), "a linked key was accepted");
}
