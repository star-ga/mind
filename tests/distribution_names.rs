// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Install and publish text names only sources this project controls. The crates.io name `mind`
//! belongs to another project, and the npm scope of the TypeScript SDK is not published from here,
//! so the docs give the source install forms and the manifests refuse an accidental publish.

use std::fs;
use std::path::{Path, PathBuf};

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn read(rel: &str) -> String {
    fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("read {rel}: {e}"))
}

/// Every `.md` file under `dir`, depth first, in a stable order.
fn markdown_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path())
        .collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            markdown_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "md") {
            out.push(p);
        }
    }
}

/// True when `text` holds `cargo install mind` as a whole word (not `mindc`, not `mind-x`).
fn names_registry_crate(text: &str) -> bool {
    const NEEDLE: &str = "cargo install mind";
    text.match_indices(NEEDLE).any(|(i, _)| {
        let next = text[i + NEEDLE.len()..].chars().next();
        !next.is_some_and(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    })
}

#[test]
fn matcher_controls() {
    assert!(names_registry_crate(
        "remains the `cargo install mind` path"
    ));
    assert!(names_registry_crate("cargo install mind\n"));
    assert!(!names_registry_crate("cargo install mindc"));
    assert!(!names_registry_crate("cargo install mind-mem"));
    assert!(!names_registry_crate(
        "cargo install --git https://github.com/star-ga/mind --tag v1"
    ));
}

#[test]
fn docs_never_install_the_registry_crate_named_mind() {
    let mut files = vec![root().join("README.md")];
    markdown_files(&root().join("docs"), &mut files);
    let hits: Vec<String> = files
        .iter()
        .filter(|p| names_registry_crate(&fs::read_to_string(p).expect("read md")))
        .map(|p| p.strip_prefix(root()).unwrap_or(p).display().to_string())
        .collect();
    assert!(
        hits.is_empty(),
        "`cargo install mind` installs another project: {hits:?}"
    );
}

#[test]
fn rust_crate_is_not_publishable() {
    let manifest: toml::Value = toml::from_str(&read("Cargo.toml")).expect("parse Cargo.toml");
    let publish = manifest.get("package").and_then(|p| p.get("publish"));
    assert_eq!(
        publish,
        Some(&toml::Value::Boolean(false)),
        "Cargo.toml needs publish = false"
    );
}

#[test]
fn ts_sdk_is_private_and_installs_from_source() {
    let pkg: serde_json::Value =
        serde_json::from_str(&read("sdk/ts/mic-map/package.json")).expect("parse package.json");
    assert_eq!(
        pkg["private"],
        serde_json::Value::Bool(true),
        "package.json needs private: true"
    );
    assert!(
        pkg.get("publishConfig").is_none(),
        "a private package has no publishConfig"
    );
    let readme = read("sdk/ts/mic-map/README.md");
    assert!(
        !readme.contains("npm install @mind/"),
        "README installs from a registry scope this repo does not publish"
    );
}
