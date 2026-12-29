// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build of a project with a dependency, and none of them a `path`, compares `Mind.lock` with
//! `Mind.toml`. A lock that is absent, not readable or stale gives one warning; the status and the
//! image are those of the project whose lock agrees. A project with a path dependency keeps its
//! refusals, and one with no dependency reads no lock.
//!
//! The address of the git dependency does not exist, and the first `git` on the path of each build
//! leaves a mark when it runs: the comparison needs neither.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::{gate, judge_native_build};

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

const MAIN7: &str = "fn main() -> i64 {\n    7\n}\n";
const URL: &str = "https://example.invalid/remote.git";
const GOES_ON: &str = " The build goes on; release 0.11 refuses it.";

fn tools_present() -> bool {
    let missing = |tool: &str| Command::new(tool).arg("--version").output().is_err();
    let ok = !["mlir-opt", "mlir-translate", "clang"]
        .into_iter()
        .any(missing);
    if !ok {
        gate::skipped("build_lock_notice_run", "MLIR tools are not installed");
    }
    ok
}

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

/// A package at `<base>/<dir>` with `tables` in its manifest, and `lock` as its `Mind.lock`.
fn package(base: &Path, dir: &str, tables: &str, lock: Option<&str>) {
    let manifest = format!(
        "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n{tables}"
    );
    write(base, &format!("{dir}/Mind.toml"), &manifest);
    write(base, &format!("{dir}/src/main.mind"), MAIN7);
    if let Some(text) = lock {
        write(base, &format!("{dir}/Mind.lock"), text);
    }
}

/// `remote` as a git dependency with `reference` (`tag = "v1"`).
fn git(reference: &str) -> String {
    format!("\n[dependencies]\nremote = {{ git = \"{URL}\", {reference} }}\n")
}

/// The lock entry of the git dependency `name`; `requested` is absent in an older lock.
fn entry(name: &str, rev: &str, requested: Option<&str>) -> String {
    let requested = requested.map_or_else(String::new, |r| format!("requested = \"{r}\"\n"));
    format!(
        "\n[[dependencies]]\nname = \"{name}\"\nsource = \"git+{URL}\"\nrev = \"{rev}\"\n{requested}tree_sha256 = \"00\"\n"
    )
}

fn lock(entries: &[String]) -> String {
    format!("schema_version = 1\n{}", entries.concat())
}

/// `mindc <args>` in `<base>/<dir>`. The `git` that it finds writes `<base>/git-ran`.
fn mindc(base: &Path, dir: &str, args: &[&str]) -> Output {
    let (home, bin) = (base.join("home"), base.join("bin"));
    fs::create_dir_all(&home).unwrap();
    let mark = base.join("git-ran");
    let script = format!("#!/bin/sh\n: > '{}'\nexit 1\n", mark.display());
    write(&bin, "git", &script);
    fs::set_permissions(bin.join("git"), fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::var("PATH").unwrap_or_default();
    let mut command = Command::new(env!("CARGO_BIN_EXE_mindc"));
    if !args.contains(&"native") {
        // Another native image turns the cache of each build off.
        command
            .env_remove("MINDC_NATIVE_ELF")
            .env_remove("MINDC_STD_DIR");
    }
    command
        .args(args)
        .current_dir(base.join(dir))
        .env("PATH", format!("{}:{path}", bin.display()))
        .env("HOME", &home)
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// The lines of `out` that name `Mind.lock`.
fn lock_lines(out: &Output) -> Vec<String> {
    let err = stderr(out);
    let lines = err.lines().filter(|line| line.contains("Mind.lock"));
    lines.map(String::from).collect()
}

/// Build `<base>/app` on `backend`: the lines about the lock, and the image, which ends with 7.
fn built(base: &Path, backend: &str) -> (Vec<String>, Vec<u8>) {
    let out = mindc(base, "app", &["build", "--backend", backend]);
    let err = stderr(&out);
    assert!(!base.join("git-ran").exists(), "a build ran git: {err}");
    if backend == "native" {
        if !judge_native_build(&out) {
            return (lock_lines(&out), Vec::new());
        }
    } else {
        assert_eq!(out.status.code(), Some(0), "{err}");
    }
    let image = base.join("app/target/debug/app");
    let status = Command::new(&image).status().expect("the program runs");
    assert_eq!(status.code(), Some(7), "{err}");
    (lock_lines(&out), fs::read(image).unwrap())
}

/// The one line of `found` is the warning for the project at `<base>/<dir>`, with each of `words`.
fn assert_warning(found: &[String], base: &Path, dir: &str, words: &[&str], case: &str) {
    assert_eq!(found.len(), 1, "{case}: {found:#?}");
    let line = &found[0];
    assert!(line.starts_with("warning[manifest]: "), "{case}: {line}");
    let place = base.canonicalize().unwrap().join(dir);
    let end = format!("; run mindc lock in {}.{GOES_ON}", place.display());
    assert!(line.ends_with(&end), "{case}: {line}");
    for word in words {
        assert!(line.contains(word), "{case}: no {word} in {line}");
    }
}

/// The tables of a manifest, its lock, and the words of the warning (none: the build is silent).
type Case = (
    &'static str,
    String,
    Option<String>,
    &'static [&'static str],
);

fn cases() -> Vec<Case> {
    let (a, b) = ("a".repeat(40), "b".repeat(40));
    let v1 = || entry("remote", &a, Some("tag:v1"));
    let one = |text: String| Some(lock(&[text]));
    let full = |rev: &str| git(&format!("rev = \"{rev}\""));
    let tag = |name: &str| git(&format!("tag = \"{name}\""));
    let two = tag("v1") + &format!("other = {{ git = \"{URL}\", tag = \"v1\" }}\n");
    let secret = tag("v1").replace("https://", "https://me:hidden@");
    let odd = tag("v1").replace("remote =", "\"re\\u001b[2Jmote\" =");
    let version = "\n[dependencies]\nremote = \"1.0\"\n".to_string();
    vec![
        // The lock does not state what the manifest asks for.
        ("tag", tag("v2"), one(v1()), &["remote", "tag:v1", "tag:v2"]),
        (
            "branch",
            git("branch = \"dev\""),
            one(entry("remote", &a, Some("branch:main"))),
            &["remote", "branch:main", "branch:dev"],
        ),
        ("rev", full(&b), one(entry("remote", &a, None)), &["remote"]),
        (
            "short rev",
            full("abc1234"),
            one(v1()),
            &["remote", "tag:v1", "rev:abc1234"],
        ),
        (
            "source",
            secret,
            one(v1()),
            &["remote", "has source", "Mind.toml names"],
        ),
        ("absent", tag("v1"), None, &["`remote`", "not found"]),
        (
            "absent, two names",
            two.clone(),
            None,
            &["`other`, `remote`", "not found"],
        ),
        (
            "broken",
            tag("v1"),
            Some("[[dependencies\n".to_string()),
            &["`remote`", "cannot read Mind.lock"],
        ),
        ("added", two, one(v1()), &["Missing from Mind.lock: other"]),
        (
            "removed",
            tag("v1"),
            Some(lock(&[entry("gone", &a, Some("tag:v1")), v1()])),
            &["Extra in Mind.lock (not in manifest): gone"],
        ),
        ("version", version.clone(), None, &["`remote`", "not found"]),
        ("odd name", odd, None, &["re\\u{1b}[2Jmote", "not found"]),
        // The silent twins.
        ("agrees by tag", tag("v1"), one(v1()), &[]),
        (
            "agrees by commit",
            full(&a),
            one(entry("remote", &a, None)),
            &[],
        ),
        ("older lock", tag("v1"), one(entry("remote", &a, None)), &[]),
        ("version, agrees", version, Some(lock(&[])), &[]),
        (
            "no dependency",
            String::new(),
            Some("[[dependencies\n".to_string()),
            &[],
        ),
    ]
}

/// Each case on `backend`: one warning or none, and always the image of a project without a lock.
fn each_case(backend: &str) {
    let plain = TempDir::new().unwrap();
    package(plain.path(), "app", "", None);
    let (said, image) = built(plain.path(), backend);
    assert_eq!(said, [""; 0]);
    for (case, tables, lock, words) in cases() {
        let td = TempDir::new().unwrap();
        package(td.path(), "app", &tables, lock.as_deref());
        let (said, found) = built(td.path(), backend);
        if words.is_empty() {
            assert_eq!(said, [""; 0], "{case}");
        } else {
            assert_warning(&said, td.path(), "app", words, case);
            assert!(!said[0].contains("hidden"), "{case}: {}", said[0]);
            assert!(!said[0].contains('\u{1b}'), "{case}: {}", said[0]);
        }
        assert!(found == image, "{case}: another image");
    }
}

#[test]
fn a_lock_that_does_not_agree_gives_one_warning_on_mlir() {
    if tools_present() {
        each_case("mlir");
    }
}

#[test]
fn a_lock_that_does_not_agree_gives_one_warning_on_native() {
    each_case("native");
}

#[test]
fn a_cached_build_and_a_list_of_sources_give_the_warning_too() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let list = "\n[targets.cpu]\nbackend = \"cpu\"\nsources = [\"src/main.mind\"]\n";
    for tables in [git("tag = \"v1\""), git("tag = \"v1\"") + list] {
        package(td.path(), "app", &tables, None);
        for cached in [false, true] {
            let out = mindc(td.path(), "app", &["build", "--backend", "mlir"]);
            let err = stderr(&out);
            assert_eq!(out.status.code(), Some(0), "{err}");
            assert_eq!(err.contains("[CACHE HIT]"), cached, "{err}");
            assert_warning(&lock_lines(&out), td.path(), "app", &["`remote`"], &err);
        }
    }
}

#[test]
fn each_member_of_a_workspace_names_its_own_folder() {
    if !tools_present() {
        return;
    }
    let td = TempDir::new().unwrap();
    let members = "[package]\nname = \"ws\"\nversion = \"0.1.0\"\n\n[workspace]\nmembers = [\"one\", \"two\"]\n";
    write(td.path(), "ws/Mind.toml", members);
    package(td.path(), "ws/one", &git("tag = \"v1\""), None);
    package(td.path(), "ws/two", &git("tag = \"v1\""), None);
    let out = mindc(td.path(), "ws", &["build", "--backend", "mlir"]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let said = lock_lines(&out);
    assert_eq!(said.len(), 2, "{said:#?}");
    for (at, dir) in ["ws/one", "ws/two"].into_iter().enumerate() {
        assert_warning(&said[at..=at], td.path(), dir, &["`remote`"], dir);
    }
}

/// The refusals and the note of a project with a path dependency keep their words.
#[test]
fn a_project_with_a_path_dependency_keeps_its_refusals() {
    let td = TempDir::new().unwrap();
    package(td.path(), "lib", "", None);
    let path = "lib = { path = \"../lib\" }\n";
    let refused = |deps: String, lock: Option<&str>| {
        package(td.path(), "app", &deps, lock);
        let out = mindc(td.path(), "app", &["build", "--backend", "mlir"]);
        let err = stderr(&out);
        assert_ne!(out.status.code(), Some(0), "{err}");
        assert!(!err.contains(GOES_ON.trim()), "{err}");
        err
    };
    let err = refused(git("tag = \"v1\"") + path, None);
    let absent = "Mind.lock not found. Run 'mindc lock' to generate it.";
    assert!(err.contains(absent), "{err}");
    let a = "a".repeat(40);
    let own =
        "\n[[dependencies]]\nname = \"lib\"\nsource = \"path:../lib\"\ntree_sha256 = \"00\"\n";
    let stale = lock(&[own.to_string(), entry("remote", &a, Some("tag:v1"))]);
    let err = refused(git("tag = \"v2\"") + path, Some(&stale));
    let words = "Mind.lock entry for 'remote' is locked at 'tag:v1' but Mind.toml asks for 'tag:v2'. \
                 Run 'mindc lock' to update.";
    assert!(err.contains(words), "{err}");
    let old = lock(&[own.to_string(), entry("remote", &a, None)]);
    let err = refused(git("tag = \"v1\"") + path, Some(&old));
    let note = "note: Mind.lock does not record which name gave the commit of 'remote'";
    assert!(err.contains(note), "{err}");
}

/// The control of `git-ran`: `mindc lock` on the same project does run git.
#[test]
fn the_mark_of_a_git_run_is_seen() {
    let td = TempDir::new().unwrap();
    package(td.path(), "app", &git("tag = \"v1\""), None);
    let out = mindc(td.path(), "app", &["lock"]);
    assert_ne!(out.status.code(), Some(0));
    assert!(td.path().join("git-ran").exists(), "{}", stderr(&out));
}
