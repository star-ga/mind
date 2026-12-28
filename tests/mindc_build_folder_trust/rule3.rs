// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Rule 3: a build folder is made of plain folders, and a writer uses its canonical path.

use super::*;

// ---------------------------------------------------------------------------
// Rule 3: a build folder is made of plain folders below the project root
// ---------------------------------------------------------------------------

/// The folder the link names is inside the project, but the build did not make it.
#[cfg(feature = "std-surface")]
#[test]
fn a_build_folder_that_goes_through_a_link_is_refused_and_takes_no_file() {
    for backend in BACKENDS {
        for (link, to) in [("target", "kept"), ("target/debug", "../kept")] {
            let td = TempDir::new().unwrap();
            let root = project(td.path(), "c", backend);
            chmod(&root.join("kept"), 0o755);
            fs::write(root.join("kept/c"), "KEPT\n").unwrap();
            if link != "target" {
                chmod(&root.join("target"), 0o755);
            }
            symlink(to, root.join(link)).unwrap();
            let out = run(&root, "022", &["build"]);
            let err = stderr(&out);
            assert_ne!(out.status.code(), Some(0), "{backend} {link}: {err}");
            assert!(err.contains("goes through the link"), "{backend}: {err}");
            assert!(err.contains(&format!("/{link} (to ")), "{backend}: {err}");
            let kept: Vec<_> = fs::read_dir(root.join("kept")).unwrap().flatten().collect();
            assert_eq!(kept.len(), 1, "{backend} {link}: {kept:?}");
            assert_eq!(fs::read(root.join("kept/c")).unwrap(), b"KEPT\n");
            // Control: with a plain folder at the link the same project gets past it.
            fs::remove_file(root.join(link)).unwrap();
            let again = stderr(&run(&root, "022", &["build"]));
            assert!(!again.contains("goes through the link"), "{again}");
            assert!(root.join("target/debug").is_dir(), "{backend}: {again}");
        }
    }
}

#[cfg(feature = "mlir-build")]
#[test]
fn an_object_folder_that_is_a_link_is_refused_and_takes_no_file() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let root = project(td.path(), "o", "mlir");
    chmod(&root.join("kept"), 0o755);
    chmod(&root.join("target"), 0o755);
    symlink("../kept", root.join("target/obj")).unwrap();
    let out = run(&root, "022", &["build"]);
    let err = stderr(&out);
    assert_ne!(out.status.code(), Some(0), "{err}");
    assert!(err.contains("goes through the link"), "{err}");
    assert_eq!(fs::read_dir(root.join("kept")).unwrap().count(), 0, "{err}");
}

/// A project below `scratch` and a link to its root: the canonical root, and the entry by the link.
fn project_by_a_link(scratch: &Path, backend: &str) -> (PathBuf, PathBuf) {
    let root = project(scratch, "c", backend);
    // The boundary, so that the manifest of the project governs its entry.
    chmod(&root.join(".git"), 0o755);
    let link = scratch.join("by_link");
    symlink(&root, &link).unwrap();
    (root.canonicalize().unwrap(), link.join("src/main.mind"))
}

/// A link to the root is no link below it: the artifact is named by the folder that was checked.
#[cfg(feature = "std-surface")]
#[test]
fn the_native_artifact_is_written_at_the_canonical_folder() {
    let td = TempDir::new().unwrap();
    let (root, entry) = project_by_a_link(td.path(), "native");
    let out = run(td.path(), "022", &["build", entry.to_str().unwrap()]);
    let err = stderr(&out);
    let image = common::judge_native_build(&out);
    assert!(root.join("target/debug").is_dir(), "{err}");
    let wrote = err.lines().find(|l| l.contains("native: wrote"));
    let canonical = root.join("target/debug/c").display().to_string();
    assert!(!image || wrote.unwrap_or("").contains(&canonical), "{err}");
}

#[cfg(feature = "mlir-build")]
#[test]
fn the_project_build_reports_the_canonical_artifact_path() {
    if !mlir_tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let (root, entry) = project_by_a_link(td.path(), "mlir");
    let args = ["build", "--verbose", entry.to_str().unwrap()];
    let out = run(td.path(), "022", &args);
    let text = String::from_utf8_lossy(&out.stdout).into_owned() + &stderr(&out);
    assert_eq!(out.status.code(), Some(0), "{text}");
    // `Output:` is printed by the project build, `Out:` by the orchestrator.
    let artifact = root.join("target/debug/c").display().to_string();
    for label in ["Output:", "Out:"] {
        let reported = text.lines().find(|l| l.trim_start().starts_with(label));
        let canonical = reported.is_some_and(|l| l.contains(&artifact));
        assert!(canonical, "{label} is not the canonical path:\n{text}");
    }
    // The object folder is the third checked folder; the link line names it.
    let object = root.join("target/obj/main.o").display().to_string();
    assert!(text.contains(&object), "{text}");
}
