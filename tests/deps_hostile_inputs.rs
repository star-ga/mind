// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `mindc lock`, `mindc fetch` and `mindc clean --cache` with a hostile `Mind.toml`, `Mind.lock`
//! or dependency folder. Each case runs the real binary with a scratch HOME, ends inside a
//! deadline, and has a positive control that shows the setup can reach the effect it guards.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use tempfile::TempDir;

const DEADLINE: Duration = Duration::from_secs(30);
const MANIFEST_HEAD: &str = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";

/// Run mindc in `dir` with HOME = `home`; `None` as rc means it was killed at the deadline.
fn mindc(
    dir: &Path,
    home: &Path,
    path_prefix: Option<&Path>,
    args: &[&str],
) -> (Option<i32>, String) {
    let log = dir.join(format!("mindc-{}.log", args.join("-").replace('/', "_")));
    let out = fs::File::create(&log).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mindc"));
    cmd.args(args).current_dir(dir).env("HOME", home);
    cmd.env_remove("GIT_ALLOW_PROTOCOL")
        .env("GIT_CONFIG_NOSYSTEM", "1");
    cmd.env("GIT_CONFIG_GLOBAL", home.join("empty.gitconfig"));
    if let Some(p) = path_prefix {
        let old = std::env::var("PATH").unwrap_or_default();
        cmd.env("PATH", format!("{}:{old}", p.display()));
    }
    cmd.stdout(Stdio::from(out.try_clone().unwrap()))
        .stderr(Stdio::from(out));
    let mut child = cmd.spawn().unwrap();
    let t0 = Instant::now();
    let rc = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break st.code();
        }
        if t0.elapsed() > DEADLINE {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    (rc, fs::read_to_string(&log).unwrap_or_default())
}

fn scratch() -> (TempDir, PathBuf, PathBuf) {
    let tmp = TempDir::new().unwrap();
    let (home, proj) = (tmp.path().join("home"), tmp.path().join("proj"));
    fs::create_dir_all(&home).unwrap();
    fs::write(home.join("empty.gitconfig"), "").unwrap();
    fs::create_dir_all(&proj).unwrap();
    (tmp, home, proj)
}

fn write_lock(proj: &Path, entries: &[(&str, &str, &str)]) {
    let mut text = String::from("schema_version = 1\n");
    for (name, source, rev) in entries {
        text.push_str(&format!(
            "\n[[dependencies]]\nname = \"{name}\"\nsource = \"{source}\"\nrev = \"{rev}\"\ntree_sha256 = \"\"\n"
        ));
    }
    fs::write(proj.join("Mind.lock"), text).unwrap();
}

fn git_cache(home: &Path) -> PathBuf {
    home.join(".mindenv/cache/git")
}

#[test]
fn a_lock_source_without_a_colon_is_refused_not_a_crash() {
    let (_tmp, home, proj) = scratch();
    fs::write(proj.join("Mind.toml"), MANIFEST_HEAD).unwrap();
    write_lock(&proj, &[("x", "git+git@nocolon", "abc")]);
    let (rc, out) = mindc(&proj, &home, None, &["fetch"]);
    assert_eq!(rc, Some(1), "fetch must end with a coded refusal: {out}");
    assert!(!out.contains("panicked"), "fetch panicked: {out}");
    let (rc, out) = mindc(&proj, &home, None, &["clean", "--cache"]);
    assert_eq!(rc, Some(0), "clean --cache must not crash: {out}");
    assert!(!out.contains("panicked"), "clean panicked: {out}");
}

#[test]
fn a_dot_lock_entry_cannot_remove_the_whole_git_cache() {
    let (_tmp, home, proj) = scratch();
    fs::write(proj.join("Mind.toml"), MANIFEST_HEAD).unwrap();
    let (a, b) = (
        git_cache(&home).join("hostA/o/r/rev1"),
        git_cache(&home).join("hostB/o/r/rev2"),
    );
    for d in [&a, &b] {
        fs::create_dir_all(d).unwrap();
        fs::write(d.join("lib.mind"), "fn f() -> i64 { 1 }\n").unwrap();
    }
    write_lock(
        &proj,
        &[
            ("x1", "git+https://", "."),
            ("x2", "git+https://./.", "."),
            ("x3", "git+https://hostB/o/r/", "rev2/.."),
            ("ok", "git+https://hostA/o/r", "rev1"),
        ],
    );
    let (rc, out) = mindc(&proj, &home, None, &["clean", "--cache"]);
    assert_eq!(rc, Some(0), "{out}");
    assert!(
        b.join("lib.mind").exists(),
        "the cache of another repository was removed: {out}"
    );
    // Positive control: the entry that names rev1 still removes exactly that folder.
    assert!(
        !a.exists(),
        "the benign entry did not remove its own cache: {out}"
    );
    assert!(
        git_cache(&home).join("hostA/o/r").exists(),
        "a parent of rev1 was removed: {out}"
    );
}

fn path_dep_project(proj: &Path, key: &str) -> PathBuf {
    let dep = proj.join("dep");
    fs::create_dir_all(&dep).unwrap();
    fs::write(dep.join("lib.mind"), "fn f() -> i64 { 1 }\n").unwrap();
    let toml = format!("{MANIFEST_HEAD}\n[dependencies]\n\"{key}\" = {{ path = \"dep\" }}\n");
    fs::write(proj.join("Mind.toml"), toml).unwrap();
    dep
}

#[test]
fn lock_replaces_a_linked_lock_file_and_never_writes_through_it() {
    let (tmp, home, proj) = scratch();
    path_dep_project(&proj, "dep");
    let victim = tmp.path().join("victim_rc");
    fs::write(&victim, "ORIGINAL\n").unwrap();
    symlink(&victim, proj.join("Mind.lock")).unwrap();
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "{out}");
    assert_eq!(
        fs::read_to_string(&victim).unwrap(),
        "ORIGINAL\n",
        "lock wrote through the link"
    );
    let md = fs::symlink_metadata(proj.join("Mind.lock")).unwrap();
    assert!(
        md.file_type().is_file(),
        "Mind.lock must be a plain file now"
    );
    // Positive control: the lock text went to the new plain file.
    assert!(
        fs::read_to_string(proj.join("Mind.lock"))
            .unwrap()
            .contains("path:dep")
    );
}

#[test]
fn lock_refuses_a_dependency_key_that_is_path_text() {
    for key in ["../x", "a\\\\b", "..", ".", "a\\nb"] {
        let (_tmp, home, proj) = scratch();
        path_dep_project(&proj, key);
        let (rc, out) = mindc(&proj, &home, None, &["lock"]);
        assert_eq!(rc, Some(2), "{key} was locked: {out}");
        assert!(out.contains("invalid dependency name"), "{key}: {out}");
        assert!(!proj.join("Mind.lock").exists(), "Mind.lock for {key}");
    }
}

/// The text of a key goes to `Mind.lock` as data: nothing runs it.
#[test]
fn lock_warns_about_a_dependency_key_that_is_no_package_name() {
    let (_tmp, home, proj) = scratch();
    path_dep_project(&proj, "$(touch MARK)");
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "{out}");
    assert_one_notice(&out, "$(touch MARK)", "deps.key_characters");
    assert!(!proj.join("MARK").exists());
    let lock = fs::read_to_string(proj.join("Mind.lock")).unwrap();
    assert!(lock.contains("name = \"$(touch MARK)\""), "{lock}");
    // Control: a package name has no warning.
    let (_t2, home2, proj2) = scratch();
    path_dep_project(&proj2, "dep");
    let (rc, out) = mindc(&proj2, &home2, None, &["lock"]);
    assert_eq!((rc, out.contains("warning[")), (Some(0), false), "{out}");
}

/// One line of `out` names release 0.11, with `place` and `code`.
fn assert_one_notice(out: &str, place: &str, code: &str) {
    let found: Vec<&str> = out.lines().filter(|l| l.contains(code)).collect();
    assert_eq!(found.len(), 1, "{out}");
    let end = format!("; release 0.11 refuses it ({code})");
    assert!(
        found[0].starts_with("warning[deps]: ") && found[0].ends_with(&end),
        "{out}"
    );
    assert!(found[0].contains(place), "{out}");
}

/// The hash of the one entry in `Mind.lock`.
fn locked_hash(proj: &Path) -> String {
    let lock = fs::read_to_string(proj.join("Mind.lock")).unwrap();
    let line = lock.lines().find(|l| l.starts_with("tree_sha256")).unwrap();
    line.split('"').nth(1).unwrap().to_string()
}

/// A link to a folder of the same dependency is followed, and the tree has the hash that 0.10.6
/// wrote into `Mind.lock`: `include -> src`, then also `loop -> .`.
#[test]
fn a_directory_link_inside_a_path_dependency_keeps_its_lock_hash() {
    let (_tmp, home, proj) = scratch();
    let dep = path_dep_project(&proj, "dep");
    fs::remove_file(dep.join("lib.mind")).unwrap();
    fs::create_dir_all(dep.join("src/inner")).unwrap();
    fs::write(dep.join("src/lib.mind"), "fn f() -> i64 { 1 }\n").unwrap();
    fs::write(dep.join("src/inner/x.txt"), "x\n").unwrap();
    symlink("src", dep.join("include")).unwrap();
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "{out}");
    let include = "5f3d3be24f92a409e9b326b9bf8c42dded187b1bf2b06f1c68b7fa0fc1edc706";
    assert_eq!(locked_hash(&proj), include);
    symlink(".", dep.join("loop")).unwrap();
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "{out}");
    let looped = "555400b7628cceff798d5a58513051ff6431badeacaeb9725657aa53272b46dd";
    assert_eq!(locked_hash(&proj), looped);
}

#[test]
fn a_directory_link_that_leaves_a_path_dependency_is_refused() {
    let (_tmp, home, proj) = scratch();
    let dep = path_dep_project(&proj, "dep");
    fs::create_dir_all(proj.join("other")).unwrap();
    fs::write(proj.join("other/o.mind"), "fn o() -> i64 { 1 }\n").unwrap();
    symlink("../other", dep.join("other")).unwrap();
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert!(rc.is_some() && rc != Some(0), "{rc:?} {out}");
    assert!(out.contains("leads outside of the dependency"), "{out}");
    // Control: without the link the same folder locks.
    fs::remove_file(dep.join("other")).unwrap();
    assert_eq!(mindc(&proj, &home, None, &["lock"]).0, Some(0));
}

#[test]
fn looping_directory_links_of_a_path_dependency_end_inside_the_deadline() {
    let (_tmp, home, proj) = scratch();
    let dep = path_dep_project(&proj, "dep");
    // Positive control first: the same folder with no link locks.
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "control: {out}");
    symlink(".", dep.join("a")).unwrap();
    symlink(".", dep.join("b")).unwrap();
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert!(rc.is_some(), "lock did not end inside {DEADLINE:?}");
    assert_ne!(rc, Some(0), "a looping folder was locked: {out}");
    assert!(
        out.contains("directory link"),
        "the refusal must name the link: {out}"
    );
}

#[test]
fn git_runs_no_remote_helper_named_by_a_manifest_url() {
    let (tmp, home, proj) = scratch();
    let (bin, mark) = (tmp.path().join("bin"), tmp.path().join("helper-ran"));
    fs::create_dir_all(&bin).unwrap();
    let helper = bin.join("git-remote-poc");
    fs::write(
        &helper,
        format!("#!/bin/sh\ntouch '{}'\nexit 1\n", mark.display()),
    )
    .unwrap();
    let mut perm = fs::metadata(&helper).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut perm, 0o755);
    fs::set_permissions(&helper, perm).unwrap();
    // Positive control: plain git with this PATH starts the helper.
    let path = format!(
        "{}:{}",
        bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let _ = Command::new("git")
        .args(["ls-remote", "poc::anything"])
        .env("PATH", &path)
        .env_remove("GIT_ALLOW_PROTOCOL")
        .output()
        .unwrap();
    assert!(mark.exists(), "control: git did not start the helper");
    fs::remove_file(&mark).unwrap();
    let toml = format!(
        "{MANIFEST_HEAD}\n[dependencies]\nd = {{ git = \"poc::anything\", branch = \"main\" }}\n"
    );
    fs::write(proj.join("Mind.toml"), toml).unwrap();
    let (rc, out) = mindc(&proj, &home, Some(&bin), &["lock"]);
    assert!(rc.is_some() && rc != Some(0), "lock: {rc:?} {out}");
    assert!(!mark.exists(), "mindc lock started git-remote-poc: {out}");
}

/// A read-only file server for `root` on localhost, for as long as the test process lives.
fn serve(root: PathBuf) -> u16 {
    use std::io::{BufRead, BufReader, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            let lines = BufReader::new(stream.try_clone().unwrap()).lines();
            let head: Vec<String> = lines
                .map_while(Result::ok)
                .take_while(|l| !l.is_empty())
                .collect();
            let path = head.first().and_then(|l| l.split([' ', '?']).nth(1));
            let file = root.join(path.unwrap_or("/").trim_start_matches('/'));
            let (status, body) = match fs::read(&file) {
                Ok(body) => ("200 OK", body),
                Err(_) => ("404 Not Found", Vec::new()),
            };
            let size = body.len();
            let head =
                format!("HTTP/1.1 {status}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n");
            let _ = stream.write_all(&[head.into_bytes(), body].concat());
        }
    });
    port
}

fn git(dir: &Path, args: &[&str]) {
    let out = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.invalid"])
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "git {args:?}: {err}");
}

/// An http:// address and user info in an address lock and fetch with a warning each. No output
/// holds the user info, also when the repository does not exist.
#[test]
fn a_git_address_that_0_11_refuses_locks_and_fetches_with_warnings() {
    let (tmp, home, proj) = scratch();
    let repo = tmp.path().join("www/r");
    fs::create_dir_all(&repo).unwrap();
    fs::write(repo.join("lib.mind"), "fn f() -> i64 { 1 }\n").unwrap();
    git(&repo, &["init", "-q", "-b", "main"]);
    git(&repo, &["add", "."]);
    git(&repo, &["commit", "-q", "-m", "one"]);
    git(&repo, &["update-server-info"]);
    let port = serve(tmp.path().join("www"));
    let manifest = |url: &str| {
        let dep = format!("d = {{ git = \"{url}\", branch = \"main\" }}");
        let toml = format!("{MANIFEST_HEAD}\n[dependencies]\n{dep}\n");
        fs::write(proj.join("Mind.toml"), toml).unwrap();
    };
    let shown = format!("http://127.0.0.1:{port}/r/.git");
    manifest(&shown);
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert_eq!(rc, Some(0), "{out}");
    assert_one_notice(&out, &shown, "deps.unchecked_transport");
    assert!(!out.contains("deps.address_user_info"), "{out}");

    manifest(&format!("http://user:s3cr3tpw@127.0.0.1:{port}/r/.git"));
    for args in [&["lock"][..], &["fetch", "--update"], &["fetch"]] {
        let (rc, out) = mindc(&proj, &home, None, args);
        assert_eq!(rc, Some(0), "{args:?}: {out}");
        assert!(!out.contains("s3cr3tpw") && !out.contains("user:"), "{out}");
        if args != ["fetch"] {
            assert_one_notice(&out, &shown, "deps.unchecked_transport");
            assert_one_notice(&out, &shown, "deps.address_user_info");
        }
    }
    let text = fs::read_to_string(git_cache(&home).join(format!(
        "user:s3cr3tpw@127.0.0.1:{port}/r/{}/lib.mind",
        locked_rev(&proj)
    )));
    assert_eq!(text.unwrap(), "fn f() -> i64 { 1 }\n");

    manifest(&format!("http://user:s3cr3tpw@127.0.0.1:{port}/none"));
    let (rc, out) = mindc(&proj, &home, None, &["lock"]);
    assert!(rc.is_some() && rc != Some(0), "lock: {rc:?} {out}");
    assert!(out.contains("cannot fetch git dep"), "{out}");
    assert!(!out.contains("s3cr3tpw") && !out.contains("user:"), "{out}");
}

fn locked_rev(proj: &Path) -> String {
    let lock = fs::read_to_string(proj.join("Mind.lock")).unwrap();
    let line = lock.lines().find(|l| l.starts_with("rev")).unwrap();
    line.split('"').nth(1).unwrap().to_string()
}
