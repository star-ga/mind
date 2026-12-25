#![cfg(feature = "pkg")]
// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The default install folder must resolve below `~/.mind/packages`. This file
//! holds ONE test because it sets HOME for the whole test process.

use std::fs;

use libmind::package::{MindManifest, build_package, install_package};
use tempfile::tempdir;

#[cfg(unix)]
#[test]
fn default_install_refuses_folder_that_resolves_outside_packages_root() {
    let work = tempdir().unwrap();
    let home = work.path().join("home");
    let packages = home.join(".mind").join("packages");
    let outside = work.path().join("outside");
    fs::create_dir_all(&packages).unwrap();
    fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, packages.join("poc-0.1.0")).unwrap();
    // SAFETY: the only test in this binary; no other thread reads the env.
    unsafe { std::env::set_var("HOME", &home) };

    let model = work.path().join("model.mlir");
    fs::write(&model, "module @main {}").unwrap();
    let manifest = MindManifest {
        name: "poc".into(),
        version: "0.1.0".into(),
        authors: vec!["x".into()],
        description: None,
        license: None,
        dependencies: None,
        files: vec!["model.mlir".into()],
        checksums: None,
    };
    let pkg = work.path().join("poc.mindpkg");
    build_package(pkg.to_str().unwrap(), &[model.to_str().unwrap()], &manifest).unwrap();

    assert!(
        install_package(pkg.to_str().unwrap(), "").is_err(),
        "linked folder accepted"
    );
    assert_eq!(
        fs::read_dir(&outside).unwrap().count(),
        0,
        "files written outside"
    );
}
