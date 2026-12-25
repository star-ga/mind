#![cfg(feature = "pkg")]
// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mind pkg install` input checks: the manifest name and version, the entry
//! types, the per-file checksums and the manifest size. Each test builds a
//! small local archive and asserts the install refuses it.

use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};

use flate2::Compression;
use flate2::write::GzEncoder;
use libmind::package::{
    MindManifest, build_package, default_install_dir, inspect_package, install_package,
};
use tar::{Builder, EntryType, Header};
use tempfile::tempdir;

enum Member<'a> {
    File(&'a str, &'a [u8]),
    /// Raw header name and link target (kept byte for byte, `./` included).
    Symlink(&'a str, &'a str),
}

fn write_pkg(dir: &Path, members: &[Member]) -> PathBuf {
    let mut builder = Builder::new(GzEncoder::new(Vec::new(), Compression::default()));
    for member in members {
        match member {
            Member::File(name, data) => {
                let mut h = Header::new_gnu();
                h.set_size(data.len() as u64);
                h.set_mode(0o644);
                builder
                    .append_data(&mut h, name, Cursor::new(*data))
                    .unwrap();
            }
            Member::Symlink(name, target) => {
                let mut h = Header::new_gnu();
                h.set_entry_type(EntryType::Symlink);
                h.set_size(0);
                h.set_mode(0o777);
                let gnu = h.as_gnu_mut().unwrap();
                gnu.name[..name.len()].copy_from_slice(name.as_bytes());
                gnu.linkname[..target.len()].copy_from_slice(target.as_bytes());
                h.set_cksum();
                builder.append(&h, std::io::empty()).unwrap();
            }
        }
    }
    let gz = builder.into_inner().unwrap().finish().unwrap();
    let pkg = dir.join("t.mindpkg");
    fs::write(&pkg, gz).unwrap();
    pkg
}

fn manifest(name: &str, version: &str, checksums: &str) -> Vec<u8> {
    format!("name = {name:?}\nversion = {version:?}\nauthors = [\"x\"]\nfiles = []\n{checksums}")
        .into_bytes()
}

fn manifest_struct(name: &str, version: &str) -> MindManifest {
    MindManifest {
        name: name.into(),
        version: version.into(),
        authors: vec!["x".into()],
        description: None,
        license: None,
        dependencies: None,
        files: vec![],
        checksums: None,
    }
}

fn install(pkg: &Path, target: &Path) -> anyhow::Result<()> {
    install_package(pkg.to_str().unwrap(), target.to_str().unwrap())
}

#[test]
fn default_dir_refuses_name_or_version_that_is_path_text() {
    for (name, version) in [
        ("../../escape", "0.1.0"),
        ("/abs/escape", "0.1.0"),
        ("poc", "/.."),
        ("poc", "1/../../x"),
        ("", "0.1.0"),
        ("poc", ""),
    ] {
        assert!(
            default_install_dir(&manifest_struct(name, version)).is_err(),
            "accepted name {name:?} version {version:?}"
        );
    }
    assert!(default_install_dir(&manifest_struct("poc", "0.1.0+b.2-rc")).is_ok());
}

#[test]
fn install_refuses_traversal_and_absolute_names() {
    for name in ["../../escape", "/abs/escape"] {
        let work = tempdir().unwrap();
        let toml = manifest(name, "0.1.0", "[checksums]\n");
        let pkg = write_pkg(work.path(), &[Member::File("package.toml", &toml)]);
        let target = work.path().join("root");
        assert!(install(&pkg, &target).is_err(), "installed name {name:?}");
    }
}

#[test]
fn install_refuses_link_entry_at_manifest_name() {
    let work = tempdir().unwrap();
    let victim = work.path().join("victim_rc");
    fs::write(&victim, b"ORIGINAL").unwrap();
    let toml = manifest("poc", "0.1.0", "[checksums]\n");
    let pkg = write_pkg(
        work.path(),
        &[
            Member::Symlink("./package.toml", "../victim_rc"),
            Member::File("package.toml", &toml),
        ],
    );
    let target = work.path().join("root");
    assert!(install(&pkg, &target).is_err(), "link entry accepted");
    assert_eq!(
        fs::read(&victim).unwrap(),
        b"ORIGINAL",
        "write went through link"
    );
}

#[test]
fn install_refuses_checksum_mismatch() {
    let work = tempdir().unwrap();
    let wrong = "0".repeat(64);
    let toml = manifest(
        "poc",
        "0.1.0",
        &format!("[checksums]\n\"model.mlir\" = {wrong:?}\n"),
    );
    let pkg = write_pkg(
        work.path(),
        &[
            Member::File("model.mlir", b"module @main {}"),
            Member::File("package.toml", &toml),
        ],
    );
    let target = work.path().join("root");
    assert!(
        install(&pkg, &target).is_err(),
        "checksum mismatch accepted"
    );
    assert!(
        !target.join("model.mlir").exists(),
        "unverified file left in place"
    );
}

#[test]
fn install_refuses_missing_checksums() {
    let work = tempdir().unwrap();
    // No [checksums] table at all, and a file with no checksum row.
    let toml = manifest("poc", "0.1.0", "");
    let pkg = write_pkg(
        work.path(),
        &[
            Member::File("model.mlir", b"module @main {}"),
            Member::File("package.toml", &toml),
        ],
    );
    assert!(
        install(&pkg, &work.path().join("a")).is_err(),
        "no checksums accepted"
    );

    let toml = manifest("poc", "0.1.0", "[checksums]\n\"other.bin\" = \"00\"\n");
    let pkg = write_pkg(
        work.path(),
        &[
            Member::File("model.mlir", b"module @main {}"),
            Member::File("package.toml", &toml),
        ],
    );
    assert!(
        install(&pkg, &work.path().join("b")).is_err(),
        "unlisted file accepted"
    );
}

#[test]
fn inspect_refuses_oversized_manifest() {
    let work = tempdir().unwrap();
    let mut toml = manifest("poc", "0.1.0", "[checksums]\n");
    let pad = format!("\n# {}\n", "x".repeat(2 << 20));
    toml.extend_from_slice(pad.as_bytes());
    let pkg = write_pkg(work.path(), &[Member::File("package.toml", &toml)]);
    assert!(
        inspect_package(pkg.to_str().unwrap()).is_err(),
        "2 MiB manifest accepted"
    );
}

#[test]
fn install_accepts_a_built_package() {
    let work = tempdir().unwrap();
    let model = work.path().join("model.mlir");
    fs::write(&model, "module @main {}").unwrap();
    let mut m = manifest_struct("demo", "0.1.0");
    m.files = vec!["model.mlir".into()];
    let pkg = work.path().join("demo.mindpkg");
    build_package(pkg.to_str().unwrap(), &[model.to_str().unwrap()], &m).unwrap();
    let target = work.path().join("root");
    install(&pkg, &target).expect("valid package installs");
    assert_eq!(
        fs::read(target.join("model.mlir")).unwrap(),
        b"module @main {}"
    );
    let installed: MindManifest =
        toml::from_str(&fs::read_to_string(target.join("package.toml")).unwrap()).unwrap();
    assert_eq!(installed.name, "demo");
}
