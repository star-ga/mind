// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Version identity: `mindc --version` and `mind --version` print the identity of the
//! running binary in exactly three lines.
//!
//! ```text
//! mind 0.10.5 (<40-hex commit>[-dirty])
//! config: profile=<release|debug> features=<sorted, comma separated> target=<triple>
//! digest: sha256:<64 hex of the running executable file>
//! ```
//!
//! The commit and config come from the build script; the digest is computed at
//! run time from the executable file, so it cannot disagree with the file that
//! was run. Every assert below reads the number or the line from the real
//! binary; none of them compares a value with itself.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[allow(dead_code)]
#[path = "../build_support/vid_source.rs"]
mod vid_source;

const MINDC: &str = env!("CARGO_BIN_EXE_mindc");
const MIND: &str = env!("CARGO_BIN_EXE_mind");

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
    took: Duration,
}

fn run_version(exe: &str) -> Run {
    let start = Instant::now();
    let out = Command::new(exe)
        .arg("--version")
        .output()
        .expect("spawn the binary");
    Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        took: start.elapsed(),
    }
}

/// One `--version` run per binary: the digest of a large debug executable is slow.
fn mindc_run() -> &'static Run {
    static RUN: OnceLock<Run> = OnceLock::new();
    RUN.get_or_init(|| run_version(MINDC))
}

fn mind_run() -> &'static Run {
    static RUN: OnceLock<Run> = OnceLock::new();
    RUN.get_or_init(|| run_version(MIND))
}

fn lines(run: &Run) -> Vec<&str> {
    assert_eq!(run.code, Some(0), "--version must exit 0: {}", run.stderr);
    assert!(
        run.stderr.is_empty(),
        "--version wrote to stderr: {}",
        run.stderr
    );
    assert!(
        run.stdout.ends_with('\n') && !run.stdout.ends_with("\n\n"),
        "--version must end in exactly one newline: {:?}",
        run.stdout
    );
    run.stdout.lines().collect()
}

fn sha256_hex(path: &Path) -> String {
    let bytes = std::fs::read(path).expect("read the executable");
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git")
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// The three-line form, for either binary.
fn check_three_lines(exe: &str, run: &Run) {
    let l = lines(run);
    assert_eq!(
        l.len(),
        3,
        "--version must print exactly three lines: {l:?}"
    );
    let want_prefix = format!("mind {} (", env!("CARGO_PKG_VERSION"));
    let inner = l[0]
        .strip_prefix(want_prefix.as_str())
        .and_then(|r| r.strip_suffix(')'))
        .unwrap_or_else(|| panic!("line 1 is not `mind <version> (<commit>)`: {:?}", l[0]));
    let commit = inner.strip_suffix("-dirty").unwrap_or(inner);
    assert!(
        commit == "unknown" || is_hex(commit, 40),
        "line 1 commit is neither 40 lowercase hex nor `unknown`: {:?}",
        l[0]
    );
    let digest = l[2]
        .strip_prefix("digest: sha256:")
        .unwrap_or_else(|| panic!("line 3 is not `digest: sha256:<hex>`: {:?}", l[2]));
    assert_eq!(
        digest,
        sha256_hex(&PathBuf::from(exe)),
        "line 3 must equal the SHA-256 of the executable file {exe}"
    );
}

#[test]
fn mindc_prints_the_three_line_identity() {
    check_three_lines(MINDC, mindc_run());
}

#[test]
fn mind_prints_the_three_line_identity() {
    check_three_lines(MIND, mind_run());
}

#[test]
fn config_line_names_profile_features_and_target() {
    for run in [mindc_run(), mind_run()] {
        let l = lines(run);
        assert_eq!(l.len(), 3, "{l:?}");
        let rest = l[1]
            .strip_prefix("config: profile=")
            .unwrap_or_else(|| panic!("line 2 is not `config: profile=...`: {:?}", l[1]));
        let (profile, rest) = rest
            .split_once(" features=")
            .unwrap_or_else(|| panic!("line 2 has no ` features=`: {:?}", l[1]));
        let (features, target) = rest
            .split_once(" target=")
            .unwrap_or_else(|| panic!("line 2 has no ` target=`: {:?}", l[1]));
        let want = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        };
        assert_eq!(profile, want, "profile of this test build");
        let list: Vec<&str> = features.split(',').filter(|f| !f.is_empty()).collect();
        let mut sorted = list.clone();
        sorted.sort_unstable();
        assert_eq!(list, sorted, "features must be sorted: {features:?}");
        assert!(
            !features.contains(' '),
            "features hold no space: {features:?}"
        );
        assert_eq!(
            list.contains(&"std-surface"),
            cfg!(feature = "std-surface"),
            "the `std-surface` feature is listed exactly when it is compiled in: {features:?}"
        );
        assert_eq!(
            list.contains(&"mlir-build"),
            cfg!(feature = "mlir-build"),
            "the `mlir-build` feature is listed exactly when it is compiled in: {features:?}"
        );
        assert!(
            target.contains(std::env::consts::ARCH) && !target.contains(' '),
            "target must be a triple of this machine: {target:?}"
        );
    }
}

#[test]
fn commit_names_head_and_the_dirty_flag_follows_the_tree() {
    let Some(head) = git(&["rev-parse", "HEAD"]) else {
        // A packaged tree has no git: the build prints MIND_BUILD_COMMIT or `unknown`.
        let l = lines(mindc_run());
        assert!(!l[0].ends_with("-dirty)"), "{l:?}");
        return;
    };
    let dirty = vid_source::tracked_dirty(Path::new(env!("CARGO_MANIFEST_DIR")));
    let want = format!(
        "mind {} ({head}{})",
        env!("CARGO_PKG_VERSION"),
        if dirty { "-dirty" } else { "" }
    );
    for run in [mindc_run(), mind_run()] {
        assert_eq!(lines(run)[0], want, "line 1 must name this checkout's HEAD");
    }
}

#[test]
fn version_returns_quickly() {
    // The digest hashes the whole executable. An unoptimised test-profile binary
    // is far slower than the release binary the one-second rule is stated for.
    let limit = if cfg!(debug_assertions) {
        Duration::from_secs(60)
    } else {
        Duration::from_secs(1)
    };
    for run in [mindc_run(), mind_run()] {
        assert!(
            run.took < limit,
            "--version took {:?}, limit {limit:?}",
            run.took
        );
    }
}

fn run_args(exe: &str, args: &[&str]) -> std::process::Output {
    Command::new(exe)
        .args(args)
        .output()
        .expect("spawn the binary")
}

#[test]
fn mind_help_lists_the_version_flag() {
    for arg in ["--help", "-h"] {
        let out = run_args(MIND, &[arg]);
        let text = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "mind {arg}: {text}");
        assert!(
            text.lines()
                .any(|l| l.trim_start().starts_with("-V, --version")),
            "`mind {arg}` must list `-V, --version`: {text}"
        );
    }
    // The `mindc --help` line of `--version` names what the flag prints now (the
    // digest line) and no longer names the removed component stability line.
    let out = run_args(MINDC, &["--help"]);
    assert_eq!(out.status.code(), Some(0), "mindc --help");
    let text = String::from_utf8_lossy(&out.stdout);
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        flat.contains("digest"),
        "`mindc --help` must name the digest line: {text}"
    );
    assert!(
        !flat.contains("component stability"),
        "`mindc --help` must not name the removed component line: {text}"
    );
}

#[test]
fn only_a_first_argument_version_flag_prints_the_identity() {
    // The one-line form of 0.10.4 (`mind <version>`, no commit) must never appear.
    let one_line = format!("mind {}", env!("CARGO_PKG_VERSION"));
    let forms: [&[&str]; 5] = [
        &["-Vh"],
        &["-hV"],
        &["-VV"],
        &["--version=1"],
        &["eval", "--version", "x.mind"],
    ];
    for args in forms {
        let out = run_args(MIND, args);
        for stream in [&out.stdout, &out.stderr] {
            let text = String::from_utf8_lossy(stream);
            assert!(
                !text.lines().any(|l| l.starts_with(&one_line)),
                "`mind {args:?}` printed a `{one_line}` line: {text}"
            );
        }
    }
    let short = run_args(MIND, &["-V"]);
    assert_eq!(short.status.code(), Some(0));
    assert_eq!(
        String::from_utf8_lossy(&short.stdout),
        mind_run().stdout,
        "`mind -V` must print the same three lines as `mind --version`"
    );
}
