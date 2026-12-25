// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc doc` writes only inside its output folder: a link planted in the
//! output folder or in the source tree never moves a write (or a read) out.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::{TempDir, tempdir};

const SRC: &str = "/// Doc text.\npub fn api_fn() -> i64 {\n    1\n}\n";
const VICTIM: &str = "ORIGINAL VICTIM CONTENT\n";

/// Run `mindc doc <args>` in `cwd`.
fn mindc_doc(cwd: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .current_dir(cwd)
        .arg("doc")
        .args(args)
        .output()
        .expect("spawn mindc doc")
}

/// `<td>/proj/src/lib.mind` and a victim file `<td>/victim` outside the project.
fn project() -> TempDir {
    let td = tempdir().expect("tempdir");
    fs::create_dir_all(td.path().join("proj/src")).unwrap();
    fs::write(td.path().join("proj/src/lib.mind"), SRC).unwrap();
    fs::write(td.path().join("victim"), VICTIM).unwrap();
    td
}

fn assert_victim_intact(td: &TempDir) {
    let got = fs::read_to_string(td.path().join("victim")).unwrap();
    assert_eq!(
        got, VICTIM,
        "mindc doc wrote through a link into the victim"
    );
}

fn assert_plain_file(path: &Path) {
    let md = fs::symlink_metadata(path).expect("output file exists");
    assert!(md.is_file(), "{} is not a plain file", path.display());
}

#[test]
fn default_out_replaces_a_link_at_index_html() {
    let td = project();
    let proj = td.path().join("proj");
    fs::create_dir_all(proj.join("target/doc")).unwrap();
    symlink(td.path().join("victim"), proj.join("target/doc/index.html")).unwrap();
    let out = mindc_doc(&proj, &["src"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_victim_intact(&td);
    assert_plain_file(&proj.join("target/doc/index.html"));
}

#[test]
fn explicit_out_replaces_links_at_page_and_search_index() {
    let td = project();
    let proj = td.path().join("proj");
    let docs = td.path().join("docs");
    fs::create_dir_all(&docs).unwrap();
    for leaf in ["lib.html", "search-index.json"] {
        symlink(td.path().join("victim"), docs.join(leaf)).unwrap();
    }
    let out_arg = format!("--out={}", docs.display());
    let out = mindc_doc(&proj, &["src", &out_arg]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_victim_intact(&td);
    assert_plain_file(&docs.join("lib.html"));
    assert_plain_file(&docs.join("search-index.json"));
}

#[test]
fn default_out_refuses_a_folder_link_that_leads_outside() {
    let td = project();
    let proj = td.path().join("proj");
    let outside = td.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::create_dir_all(proj.join("target")).unwrap();
    symlink(&outside, proj.join("target/doc")).unwrap();
    let out = mindc_doc(&proj, &["src"]);
    assert!(
        !out.status.success(),
        "a doc folder link outside was followed"
    );
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
}

#[test]
fn a_module_subfolder_link_in_out_is_refused() {
    let td = project();
    let proj = td.path().join("proj");
    fs::create_dir_all(proj.join("src/sub")).unwrap();
    fs::write(proj.join("src/sub/inner.mind"), SRC).unwrap();
    let (docs, outside) = (td.path().join("docs"), td.path().join("outside"));
    fs::create_dir_all(&docs).unwrap();
    fs::create_dir_all(&outside).unwrap();
    symlink(&outside, docs.join("sub")).unwrap();
    let out_arg = format!("--out={}", docs.display());
    let out = mindc_doc(&proj, &["src", &out_arg]);
    assert!(
        !out.status.success(),
        "a page was written through a folder link"
    );
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 0);
}

#[test]
fn a_page_for_a_source_outside_the_common_folder_stays_inside_out() {
    let td = project();
    let proj = td.path().join("proj");
    let ext = td.path().join("ext");
    fs::create_dir_all(&ext).unwrap();
    fs::write(ext.join("far.mind"), SRC).unwrap();
    let far = ext.join("far.mind").display().to_string();
    let _ = mindc_doc(&proj, &[&far, "src/lib.mind"]);
    assert!(
        !ext.join("far.html").exists(),
        "a page was written next to the source, outside the output folder"
    );
}

#[test]
fn the_walk_does_not_enter_a_folder_link() {
    let td = project();
    let proj = td.path().join("proj");
    let outside = td.path().join("outside");
    fs::create_dir_all(&outside).unwrap();
    fs::write(
        outside.join("hidden.mind"),
        SRC.replace("api_fn", "outside_fn"),
    )
    .unwrap();
    symlink(&outside, proj.join("src/ext")).unwrap();
    symlink(proj.join("src"), proj.join("src/again")).unwrap();
    let out = mindc_doc(&proj, &["src"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let index = fs::read_to_string(proj.join("target/doc/search-index.json")).unwrap();
    assert!(
        index.contains("api_fn"),
        "the plain source was not documented"
    );
    assert!(
        !index.contains("outside_fn"),
        "the walk entered a folder link"
    );
}
