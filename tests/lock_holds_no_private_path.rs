// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Mind.lock` is a tracked file, so it names no folder of the machine that wrote it.
//!
//! `mindc lock` wrote the absolute path of each dependency into the field `source_resolved`:
//! the folder of the user, or the cache folder below their home. Cases:
//!
//! 1. two folders with equal content get equal bytes, with a path and with a git dependency;
//! 2. a lock with the old field and a lock without it are both true, also for a build;
//! 3. a real drift is still found in both forms;
//! 4. `lock --check` accepts each lock of the tools in this repository.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN: &str = "fn main() -> i64 {\n    0\n}\n";

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn package(base: &Path, name: &str, deps: &str) -> PathBuf {
    let text = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n{deps}"
    );
    write(base, &format!("{name}/Mind.toml"), &text);
    write(base, &format!("{name}/src/main.mind"), MAIN);
    base.join(name)
}

/// `<base>/app` that depends on `<base>/lib` and on what `more` says.
fn app(base: &Path, more: &str) -> PathBuf {
    package(base, "lib", "");
    let deps = format!("\n[dependencies]\nlib = {{ path = \"../lib\" }}\n{more}");
    package(base, "app", &deps)
}

/// `mindc <args>` in `dir`, with the home folder `<base of dir>/home`.
fn mindc(dir: &Path, args: &[&str]) -> Output {
    let home = dir.parent().unwrap().join("home");
    fs::create_dir_all(&home).unwrap();
    Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(args)
        .current_dir(dir)
        .env("HOME", &home)
        .env("USERPROFILE", &home)
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The text of the lock that `mindc lock` writes for `app`.
fn locked(app: &Path) -> String {
    let out = mindc(app, &["lock"]);
    assert!(out.status.success(), "mindc lock: {}", stderr(&out));
    fs::read_to_string(app.join("Mind.lock")).unwrap()
}

/// `lock --check` of `app`: `None` for a true lock, else the text of the refusal.
fn refusal(app: &Path) -> Option<String> {
    let out = mindc(app, &["lock", "--check"]);
    (!out.status.success()).then(|| stderr(&out))
}

/// `lock` as the compiler before this rule wrote it: with the folder of the dependency.
fn old_form(lock: &str, resolved: &Path) -> String {
    assert!(!lock.contains("source_resolved"), "{lock}");
    format!("{lock}source_resolved = '{}'\n", resolved.display())
}

/// The locks of two folders whose names have no common part. Neither name is in a lock.
fn equal_in_two_folders(more: &str) -> String {
    let texts = ["first-user-folder", "second-place"].map(|name| {
        let td = TempDir::with_prefix(name).unwrap();
        let text = locked(&app(td.path(), more));
        assert!(!text.contains(name), "{text}");
        assert!(!text.contains(".mindenv"), "{text}");
        text
    });
    assert_eq!(texts[0], texts[1]);
    texts[0].clone()
}

#[test]
fn two_folders_with_a_path_dependency_get_equal_bytes() {
    let text = equal_in_two_folders("");
    // Control: the entry of the dependency is there.
    assert!(text.contains("source = \"path:../lib\""), "{text}");
}

#[cfg(unix)]
#[test]
fn two_folders_with_a_git_dependency_get_equal_bytes() {
    // The repository lies outside of both folders: its URL is in the manifest, so in the lock.
    let td = TempDir::with_prefix("shared-repository").unwrap();
    let repo = package(td.path(), "repo", "");
    let git = |args: &[&str]| {
        let mut git = Command::new("git");
        git.args(["-c", "user.name=Test", "-c", "user.email=test@test.test"]);
        let out = git.args(args).current_dir(&repo).output().unwrap();
        assert!(out.status.success(), "git {args:?}: {}", stderr(&out));
        String::from_utf8_lossy(&out.stdout).trim().to_string()
    };
    git(&["init", "--quiet", "--initial-branch=main"]);
    git(&["add", "-A"]);
    git(&["commit", "--quiet", "-m", "init"]);
    let sha = git(&["rev-parse", "HEAD"]);
    let url = format!("file://{}", repo.display());
    let text = equal_in_two_folders(&format!("g = {{ git = \"{url}\", rev = \"{sha}\" }}\n"));
    // Control: the lock names the commit, and only the URL of the manifest has a folder.
    assert!(text.contains(&format!("rev = \"{sha}\"")), "{text}");
    assert!(!text.replace(&url, "").contains("shared-repository"));
}

#[test]
fn a_lock_with_the_old_field_is_true_and_a_drift_is_found_in_both_forms() {
    let td = TempDir::new().unwrap();
    let app = app(td.path(), "");
    let new = locked(&app);
    let manifest = libmind::project::load_manifest(&app).unwrap();
    let build_accepts = || libmind::deps::resolve_and_verify_deps(&app, &manifest).is_ok();
    let lib = td.path().join("lib/src/main.mind");
    let elsewhere = Path::new("/another/machine/lib");
    for text in [
        new.clone(),
        old_form(&new, &td.path().join("lib")),
        old_form(&new, elsewhere),
    ] {
        fs::write(app.join("Mind.lock"), &text).unwrap();
        assert_eq!(refusal(&app), None, "{text}");
        assert!(build_accepts(), "{text}");
        fs::write(&lib, format!("{MAIN}\n")).unwrap();
        assert!(refusal(&app).unwrap().contains("stale"), "{text}");
        assert!(!build_accepts(), "{text}");
        fs::write(&lib, MAIN).unwrap();
    }
    // `--update` of another package copies the entry and leaves the old field out.
    let out = mindc(&app, &["lock", "--update", "other"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(fs::read_to_string(app.join("Mind.lock")).unwrap(), new);
}

/// The folders below `dir` that hold a lock. A folder with a dot is work of a build.
fn locked_packages(dir: &Path, out: &mut Vec<PathBuf>) {
    if dir.join("Mind.lock").is_file() {
        out.push(dir.to_path_buf());
    }
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let hidden = path.file_name().unwrap().to_str().unwrap().starts_with('.');
        if path.is_dir() && !hidden {
            locked_packages(&path, out);
        }
    }
}

#[test]
fn each_lock_of_this_repository_is_true() {
    let mut packages = Vec::new();
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools");
    locked_packages(&tools, &mut packages);
    assert!(packages.len() >= 13, "{packages:?}");
    for package in packages {
        let mut check = Command::new(env!("CARGO_BIN_EXE_mindc"));
        let out = check.args(["lock", "--check"]).current_dir(&package);
        let out = out.output().unwrap();
        assert!(out.status.success(), "{package:?}: {}", stderr(&out));
    }
}
