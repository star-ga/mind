// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Version identity top-up (release qualification): the three `--version` lines of
//! `mindc` and `mind` are the same bytes whatever back end is selected, whatever
//! the current folder is, and whatever the locale is.
//!
//! Each test runs the real binary and compares its stdout with a baseline that
//! is itself checked against the file on disk (three lines, line 3 equal to the
//! SHA-256 of the executable), so a case never compares a value with itself.
//! Every case also needs exit 0 and an empty stderr: a back-end selector that
//! makes `--version` fail, or that runs a build instead, is a failure.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
const MIND: &str = env!("CARGO_BIN_EXE_mind");

/// A `Mind.toml` that only declares the back end of the build.
fn manifest(backend: &str) -> String {
    format!(
        "[package]\nname = \"vidprobe\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"{backend}\"\n"
    )
}

/// A fresh, empty folder below the cargo test scratch area.
fn folder(tag: &str, manifest_text: Option<&str>) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("version_id_invariance");
    let dir = dir.join(format!("{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("make the probe folder");
    if let Some(text) = manifest_text {
        std::fs::write(dir.join("Mind.toml"), text).expect("write Mind.toml");
    }
    dir
}

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run(exe: &str, dir: &Path, args: &[&str], env: &[(&str, &str)]) -> Run {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .current_dir(dir)
        .env_remove("LC_ALL")
        .env_remove("LANG")
        .env_remove("LANGUAGE");
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn the binary");
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

fn sha256_hex(exe: &str) -> String {
    let bytes = std::fs::read(exe).expect("read the executable");
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The identity of `exe` as printed in a clean folder with a clean environment,
/// after proof that it is the three-line form with the true digest.
fn baseline(exe: &'static str) -> &'static str {
    static MINDC_BASE: OnceLock<String> = OnceLock::new();
    static MIND_BASE: OnceLock<String> = OnceLock::new();
    // One folder for each binary: the two cells fill in parallel threads, and a folder that
    // both used was removed by one thread while the other started its binary in it.
    let (cell, tag) = if exe == MINDC {
        (&MINDC_BASE, "baseline-mindc")
    } else {
        (&MIND_BASE, "baseline-mind")
    };
    cell.get_or_init(|| {
        let r = run(exe, &folder(tag, None), &["--version"], &[]);
        assert_eq!(r.code, Some(0), "{exe} --version: {}", r.stderr);
        assert!(r.stderr.is_empty(), "stderr: {}", r.stderr);
        let lines: Vec<&str> = r.stdout.lines().collect();
        assert_eq!(lines.len(), 3, "three lines expected: {:?}", r.stdout);
        assert!(r.stdout.ends_with('\n') && !r.stdout.ends_with("\n\n"));
        assert!(
            lines[0].starts_with(&format!("mind {} (", env!("CARGO_PKG_VERSION"))),
            "line 1: {:?}",
            lines[0]
        );
        assert!(lines[1].starts_with("config: profile="), "{:?}", lines[1]);
        assert_eq!(
            lines[2],
            format!("digest: sha256:{}", sha256_hex(exe)),
            "line 3 must be the SHA-256 of the file {exe}"
        );
        r.stdout
    })
    .as_str()
}

/// `--version` with `args` in `dir` under `env` must print exactly the baseline.
fn assert_same(exe: &'static str, label: &str, dir: &Path, args: &[&str], env: &[(&str, &str)]) {
    let want = baseline(exe);
    let r = run(exe, dir, args, env);
    assert_eq!(
        r.code,
        Some(0),
        "[{label}] {exe} {args:?} in {dir:?} env {env:?} must exit 0; stderr: {}",
        r.stderr
    );
    assert!(r.stderr.is_empty(), "[{label}] stderr: {}", r.stderr);
    assert_eq!(
        r.stdout, want,
        "[{label}] {exe} {args:?} in {dir:?} env {env:?} printed other bytes than the baseline"
    );
}

#[test]
fn mindc_version_is_the_same_for_every_way_to_select_a_backend() {
    // Default: no flag, no manifest.
    let plain = folder("be-default", None);
    assert_same(MINDC, "default", &plain, &["--version"], &[]);
    // The target selector of the top-level command line.
    for target in ["cpu", "gpu"] {
        assert_same(
            MINDC,
            "--target",
            &plain,
            &["--version", "--target", target],
            &[],
        );
    }
    // `--backend native` and `--backend mlir`, each without and with a manifest.
    for backend in ["native", "mlir"] {
        assert_same(
            MINDC,
            &format!("--backend {backend}"),
            &plain,
            &["--version", "build", "--backend", backend],
            &[],
        );
    }
    // A `[build] backend` key of the Mind.toml in the current folder, for each
    // value, and for a value that no back end has (the manifest is not read).
    for backend in ["native", "mlir", "no-such-backend"] {
        let dir = folder(&format!("be-manifest-{backend}"), Some(&manifest(backend)));
        assert_same(
            MINDC,
            &format!("[build] backend = {backend}"),
            &dir,
            &["--version"],
            &[],
        );
        assert_same(
            MINDC,
            &format!("[build] backend = {backend} + build"),
            &dir,
            &["--version", "build"],
            &[],
        );
    }
    // A flag that disagrees with the manifest (a build refuses it, E2044) must
    // not stop the version from printing.
    for (declared, flag) in [("native", "mlir"), ("mlir", "native")] {
        let dir = folder(
            &format!("be-conflict-{declared}"),
            Some(&manifest(declared)),
        );
        assert_same(
            MINDC,
            &format!("manifest {declared} + --backend {flag}"),
            &dir,
            &["--version", "build", "--backend", flag],
            &[],
        );
    }
}

#[test]
fn mind_version_ignores_a_manifest_backend_key_and_every_selector_flag() {
    // The manifest of the current folder is a selector `mind` can see.
    for backend in ["native", "mlir"] {
        let dir = folder(
            &format!("mind-manifest-{backend}"),
            Some(&manifest(backend)),
        );
        assert_same(MIND, "mind manifest", &dir, &["--version"], &[]);
        assert_same(MIND, "mind -V manifest", &dir, &["-V"], &[]);
    }
    // `mind eval` has back-end selectors (`--gpu-backend`, `--mlir-exec`,
    // `--device`, `--jit`); the clap flag took the version before them, so a
    // version request followed by one must still print and exit 0.
    let dir = folder("mind-selectors", None);
    let cases: [&[&str]; 6] = [
        &["--version", "eval", "--gpu-backend", "rocm", "x.mind"],
        &["--version", "eval", "--gpu-backend", "cuda", "x.mind"],
        &["--version", "eval", "--mlir-exec", "x.mind"],
        &["--version", "eval", "--device", "gpu", "x.mind"],
        &["-V", "eval", "--jit", "x.mind"],
        &["-V", "eval", "--device", "gpu", "--gpu-backend", "rocm"],
    ];
    for args in cases {
        assert_same(MIND, "mind selector", &dir, args, &[]);
    }
}

#[cfg(unix)]
#[test]
fn version_is_the_same_when_argv0_is_a_relative_name() {
    use std::os::unix::process::CommandExt;
    // The digest names the file that ran (`current_exe`), never argv[0]: a
    // decoy file with the name of argv[0] sits in the current folder, and a
    // name that exists nowhere is tried as well.
    let dir = folder("argv0", None);
    std::fs::write(dir.join("vid-decoy"), b"not the executable").expect("write the decoy");
    for exe in [MINDC, MIND] {
        let want = baseline(exe);
        for arg0 in ["vid-decoy", "./vid-decoy", "vid-missing"] {
            let out = Command::new(exe)
                .arg0(arg0)
                .arg("--version")
                .current_dir(&dir)
                .output()
                .expect("spawn the binary");
            assert_eq!(out.status.code(), Some(0), "{exe} with argv[0] {arg0:?}");
            assert!(out.stderr.is_empty(), "stderr with argv[0] {arg0:?}");
            assert_eq!(
                String::from_utf8_lossy(&out.stdout),
                want,
                "{exe} with argv[0] {arg0:?} printed other bytes than the baseline"
            );
        }
    }
}

#[test]
fn version_is_the_same_from_two_different_folders() {
    let a = folder("dir-a", None);
    let b = folder("dir-b-with-a-longer-name", Some(&manifest("native")));
    let deep = b.join("x").join("y").join("a-much-deeper-folder");
    std::fs::create_dir_all(&deep).expect("make the deep folder");
    let others = [
        a,
        b,
        deep,
        PathBuf::from(env!("CARGO_MANIFEST_DIR")),
        PathBuf::from("/"),
    ];
    for exe in [MINDC, MIND] {
        for dir in &others {
            assert_same(exe, "folder", dir, &["--version"], &[]);
        }
    }
}

/// Of the names that `locale -a` printed in `listing`, up to two that carry a
/// UTF-8 variant of a locale the test wants, spelled as the host spells them
/// (Linux lists `en_GB.utf8`, macOS lists `en_GB.UTF-8`), in a fixed order.
fn pick_locales(listing: &str) -> Vec<String> {
    let have: Vec<&str> = listing.lines().map(str::trim).collect();
    let mut picked = Vec::new();
    for base in ["en_GB", "de_DE", "tr_TR", "en_US", "C"] {
        let name = have.iter().find(|h| {
            let h = h.to_ascii_lowercase();
            h == format!("{}.utf8", base.to_ascii_lowercase())
                || h == format!("{}.utf-8", base.to_ascii_lowercase())
        });
        picked.extend(name.map(|n| (*n).to_string()));
    }
    picked.truncate(2);
    picked
}

#[test]
fn locale_names_are_picked_from_either_utf8_spelling() {
    let linux = "C\nC.utf8\nen_GB.utf8\nen_US.utf8\nPOSIX\n";
    assert_eq!(pick_locales(linux), ["en_GB.utf8", "en_US.utf8"]);
    let mac = "C\nde_DE.UTF-8\nen_US.UTF-8\nPOSIX\n";
    assert_eq!(pick_locales(mac), ["de_DE.UTF-8", "en_US.UTF-8"]);
    assert_eq!(
        pick_locales("C\nPOSIX\nxx_YY.UTF-8\n"),
        Vec::<String>::new()
    );
    assert_eq!(pick_locales(""), Vec::<String>::new());
}

#[test]
fn version_is_the_same_under_c_and_another_installed_locale() {
    // `locale` does not exist on Windows; then no name can be checked and the
    // fallback names are set anyway (the C library falls back to C).
    let listing = Command::new("locale").arg("-a").output();
    let listed = listing
        .ok()
        .filter(|o| o.status.success())
        .map(|o| pick_locales(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default();
    let (locales, how) = if listed.is_empty() {
        let fallback = ["en_US.UTF-8", "de_DE.UTF-8"];
        (
            fallback.map(String::from).to_vec(),
            "not listed by `locale -a`",
        )
    } else {
        (listed, "listed by `locale -a`")
    };
    eprintln!("version_id_invariance: locales used = C and {locales:?} ({how})");
    let dir = folder("locale", None);
    for exe in [MINDC, MIND] {
        assert_same(exe, "LC_ALL=C", &dir, &["--version"], &[("LC_ALL", "C")]);
        for loc in &locales {
            assert_same(
                exe,
                "LC_ALL=<other>",
                &dir,
                &["--version"],
                &[("LC_ALL", loc)],
            );
        }
        // A German message language and a decimal-comma numeric locale name
        // (not installed everywhere: the C library falls back to C, which is
        // the point: no value of these may change a byte).
        assert_same(
            exe,
            "LANG+LANGUAGE",
            &dir,
            &["--version"],
            &[("LANG", "de_DE.UTF-8"), ("LANGUAGE", "de")],
        );
    }
}
