// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Permanent tests for reproducers 03, 04, 06, 07 and 08 of a downstream audit of the compiler (09
//! is in `audit_repro_manifest_keys.rs`). No feature gate: the file runs in every CI profile. A
//! refusal made before the link (a source file outside the root, a second program entry) is
//! asserted everywhere. The diagnostics of a module with a construct that lowering refuses are
//! asserted in each profile that has `std-surface`.
//! A control that must BUILD needs the MLIR back end: it is asserted under `mlir-build`,
//! and without that feature the twin row asserts exit 1 with E5003 naming the missing feature.

#[path = "audit_repro/case.rs"]
mod case;
mod common;

#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "std-surface"))]
use case::bounded_image;
use case::{NO_BACKEND, assert_control, build_in, build_project, case_dir, manifest, mindc};
use std::process::Command;

/// Reproducer 03, the text. A compiler with no native backend refuses a CPU executable with the
/// first sentence consumers read and now names the real cause; a module that failed to compile is
/// not blamed on the missing feature.
#[test]
fn the_refusal_of_a_compiler_without_a_native_backend_names_that_cause() {
    use libmind::diagnostics::capability::FallbackReason;
    use libmind::diagnostics::toolchain::fallback_link_refusal;
    let text = fallback_link_refusal(FallbackReason::NoNativeBackend);
    assert!(
        text.contains("refusing to link a runtime-JIT fallback object")
            && text.contains(NO_BACKEND),
        "{text}"
    );
    let other = fallback_link_refusal(FallbackReason::SourceNotNativelyCompilable);
    assert!(!other.contains("mlir-build"), "{other}");
}

/// Reproducer 03, the build. The smallest program builds where the back end exists; where it
/// does not, the build refuses with E5003 and says why (the base text named no cause).
#[test]
fn the_smallest_program_builds_or_names_the_missing_backend() {
    let (dir, code, stderr) = build_project(
        "repro03",
        &manifest("src/main.mind", ""),
        &[("src/main.mind", "fn main() -> i64 { 0 }\n")],
    );
    assert_control(&dir, code, &stderr, "multiple definition", "03");
}

/// Reproducer 04. A refused construct (E2038) in a module that ALSO has another error used to
/// reach lowering through the runtime-JIT embed, and the fail-closed backstop there panicked
/// (`lowering_refusals.rs`) instead of printing the diagnostic.
#[cfg(feature = "std-surface")]
#[test]
fn a_refused_construct_in_a_project_build_is_a_diagnostic_not_a_panic() {
    let src = "fn same(a: i64, b: i64) -> i64 {\n    if missing(a) != missing(b) { return 0; }\n    1\n}\n\nfn main() -> i64 {\n    same(1, 2)\n}\n";
    let (dir, code, stderr) = build_project(
        "repro04",
        &manifest("src/main.mind", ""),
        &[("src/main.mind", src)],
    );
    // Windows names the file by its canonical path, with `\`: the location is compared with `/`.
    let stderr = stderr.replace('\\', "/");
    // Positive control: `check` prints E2038 for the same file, so the code exists.
    let check = mindc()
        .arg("check")
        .arg(dir.join("src/main.mind"))
        .output()
        .expect("spawn check");
    let checked = String::from_utf8_lossy(&check.stderr).into_owned()
        + &String::from_utf8_lossy(&check.stdout);
    assert!(
        checked.contains("E2038"),
        "control: check prints E2038: {checked}"
    );
    assert!(
        !stderr.contains("panicked") && !stderr.contains("RUST_BACKTRACE"),
        "the build panicked instead of printing a diagnostic: {stderr}"
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains("E2038") && stderr.contains("src/main.mind:2:8"),
        "the E2038 diagnostic with its file and line must be printed: {stderr}"
    );
    // Each code has its own location line: the header of the diagnostic, then `-->` with the file
    // and the line. The location of one code must not stand in for the other.
    let lines: Vec<&str> = stderr.lines().collect();
    for code in ["E2003", "E2038"] {
        assert!(
            lines.windows(2).any(|w| w[0].contains(code)
                && w[1].contains("-->")
                && w[1].contains("src/main.mind:2:8")),
            "{code} must be printed with its file and line: {stderr}"
        );
    }
}

/// A control that cannot run for want of `mlir-opt` passes outside `MIND_BENCH_REQUIRE` and FAILS
/// inside it: a required exec tier must run the control. The 03 control runs as a child with
/// `MLIR_OPT` pointing nowhere, once without and once with the variable.
#[cfg(feature = "mlir-build")]
#[test]
fn a_missing_mlir_tool_fails_the_control_under_bench_require() {
    let child = |require: bool| {
        let mut c = Command::new(std::env::current_exe().expect("test exe"));
        c.args([
            "--exact",
            "the_smallest_program_builds_or_names_the_missing_backend",
            "--test-threads=1",
        ])
        .env("MLIR_OPT", "/nonexistent/mlir-opt")
        .env_remove("MIND_BENCH_REQUIRE");
        if require {
            c.env("MIND_BENCH_REQUIRE", "1");
        }
        c.output().expect("run child test")
    };
    let relaxed = child(false);
    let out = String::from_utf8_lossy(&relaxed.stdout);
    assert!(
        relaxed.status.success() && out.contains("1 passed"),
        "control: the E5004 row passes without the variable: {out}"
    );
    let required = child(true);
    let out = String::from_utf8_lossy(&required.stdout);
    assert!(!required.status.success(), "E5004 must fail: {out}");
    assert!(out.contains("is a failure (no MLIR tools)"), "{out}");
}

/// Reproducer 06. A package has ONE program entry. A second `fn main` is refused BEFORE the
/// link, with the rule and both files named; the user never reads the raw linker text, and the
/// refused build leaves no artifact.
#[test]
fn two_program_entries_are_refused_by_name_before_the_link() {
    let main = "fn main() -> i64 { 0 }\n";
    let (dir, code, stderr) = build_project(
        "repro06b",
        &manifest("src/first.mind", ""),
        &[("src/first.mind", main), ("src/second.mind", main)],
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(
        !dir.join("t").exists(),
        "a refused build must leave no artifact"
    );
    assert!(
        stderr.contains("first.mind") && stderr.contains("second.mind"),
        "both files must be named: {stderr}"
    );
    assert!(
        stderr.contains("one program entry"),
        "the rule must be stated: {stderr}"
    );
    assert!(
        stderr.contains("workspace"),
        "the way out must be stated: {stderr}"
    );
    assert!(
        !stderr.contains("multiple definition"),
        "raw linker text: {stderr}"
    );
    assert!(!stderr.contains("panicked"), "{stderr}");
}

/// Reproducer 06, the control: one entry plus a helper module is not a second entry.
#[test]
fn one_program_entry_plus_a_helper_module_is_not_refused() {
    let (dir, code, stderr) = build_project(
        "repro06ok",
        &manifest("src/first.mind", ""),
        &[
            ("src/first.mind", "fn main() -> i64 { 0 }\n"),
            (
                "src/helper.mind",
                "// fn main\nfn main_loop() -> i64 { 1 }\n",
            ),
        ],
    );
    assert_control(&dir, code, &stderr, "one program entry", "06");
}

/// Reproducer 06, case a. A non-entry `main.mind` is refused by name: it collapses to the crate
/// root and cannot be imported.
#[cfg(feature = "cross-module-imports")]
#[test]
fn a_reserved_main_module_is_refused_by_name() {
    let main = "fn main() -> i64 { 0 }\n";
    let (_dir, code, stderr) = build_project(
        "repro06a",
        &manifest("src/tool.mind", ""),
        &[("src/main.mind", main), ("src/tool.mind", main)],
    );
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains("reserved crate-root name `main`"),
        "{stderr}"
    );
}

/// Reproducer 06, case a, below a linked source folder. The source set is read below the
/// canonical folder of the entry, so the rule takes that folder as the source root. On Windows
/// each canonical path has another form than the folder the build started in.
#[cfg(all(unix, feature = "cross-module-imports"))]
#[test]
fn a_reserved_main_module_below_a_linked_source_folder_is_refused_by_name() {
    let main = "fn main() -> i64 { 0 }\n";
    let dir = case_dir("repro06alink");
    std::fs::create_dir_all(dir.join("real")).expect("create the folder");
    std::fs::write(dir.join("Mind.toml"), manifest("src/tool.mind", "")).expect("manifest");
    std::fs::write(dir.join("real/main.mind"), main).expect("main file");
    std::fs::write(dir.join("real/tool.mind"), main).expect("entry file");
    std::os::unix::fs::symlink("real", dir.join("src")).expect("symlink");
    let (code, stderr) = build_in(&dir);
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains("reserved crate-root name `main`"),
        "{stderr}"
    );
}

/// Reproducer 08. A source file that is a symlink to a target outside the package root is
/// refused, the message names the link and the rule, and the rule is written in `docs/cli.md`. A
/// hard copy of the same file is the control.
#[cfg(unix)]
#[test]
fn a_symlinked_source_outside_the_root_is_refused_and_the_rule_is_documented() {
    let body = "fn main() -> i64 { 0 }\n";
    let base = case_dir("repro08");
    std::fs::write(base.join("shared.mind"), body).expect("shared file");
    let pkg = base.join("pkg");
    std::fs::create_dir_all(pkg.join("src")).expect("create pkg");
    std::fs::write(pkg.join("Mind.toml"), manifest("src/main.mind", "")).expect("manifest");
    std::os::unix::fs::symlink("../../shared.mind", pkg.join("src/main.mind")).expect("symlink");
    let (code, stderr) = build_in(&pkg);
    assert_eq!(code, 1, "{stderr}");
    assert!(
        stderr.contains("resolves outside project root") && stderr.contains("src/main.mind"),
        "the refusal must name the file and the rule: {stderr}"
    );
    std::fs::remove_file(pkg.join("src/main.mind")).expect("remove link");
    std::fs::write(pkg.join("src/main.mind"), body).expect("hard copy");
    let (code, stderr) = build_in(&pkg);
    assert_control(&pkg, code, &stderr, "resolves outside project root", "08");
    let cli = include_str!("../docs/cli.md");
    assert!(
        cli.contains("must resolve inside the project root"),
        "docs/cli.md must state the source-file rule"
    );
}

/// Reproducer 02. A build that is not a release tag must say so:
/// line 1 of `--version` carries the 40-hex commit of the checkout this binary was built from,
/// line 3 carries the sha256 of the running executable FILE. Both are compared with an independent
/// reading (git, a hash of the file), so a constant or a stale value fails.
#[test]
fn the_version_line_names_the_commit_and_the_binary_digest() {
    use sha2::{Digest, Sha256};
    let exe = env!("CARGO_BIN_EXE_mindc");
    let out = mindc().arg("--version").output().expect("run --version");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(out.status.code(), Some(0), "{text}");
    assert_eq!(lines.len(), 3, "three identity lines expected: {text}");
    let commit = lines[0]
        .split('(')
        .nth(1)
        .and_then(|s| s.strip_suffix(')'))
        .map(|s| s.strip_suffix("-dirty").unwrap_or(s))
        .unwrap_or("");
    assert!(
        commit.len() == 40
            && commit
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        "line 1 names no 40-hex commit: {text}"
    );
    let head = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    // A packaged tree has no git: only then is the commit compared by shape alone.
    if let Some(head) = head {
        assert_eq!(
            commit, head,
            "line 1 must name the checkout this binary was built from"
        );
    }
    let want: String = Sha256::digest(std::fs::read(exe).expect("read the executable"))
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        lines[2].strip_prefix("digest: sha256:"),
        Some(want.as_str()),
        "line 3 must be the sha256 of the executable file: {text}"
    );
}

/// Reproducer 07 of a downstream audit. The help text of `--native-profile` called a request
/// "over-cap", but the bounded allocator maps memory past its 768 MiB arena on demand. The help
/// states each fact that runs here: a request above 2^46 bytes, or one the host cannot map (an
/// address-space limit), gets 0 in user code only with the leading comment line
/// `// mind: native_alloc = ret0`; without the line, and at an array literal site with or without
/// it, the image exits 70 with `error: native arena exhausted`.
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "std-surface"))]
#[test]
fn the_bounded_profile_help_matches_what_the_allocator_does() {
    let help = mindc()
        .args(["build", "--help"])
        .output()
        .expect("run build --help");
    let text = String::from_utf8_lossy(&help.stdout)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        !text.contains("over-cap"),
        "the help must not name a cap the allocator does not enforce"
    );
    for clause in [
        "A request above 2^46 bytes (or one the host cannot map) gets 0 in user code",
        "only with the leading comment line `// mind: native_alloc = ret0`; without that line,",
        "and at an array literal site, the program exits 70 with \"error: native arena exhausted\".",
    ] {
        assert!(
            text.contains(clause),
            "the help must state: {clause}\n{text}"
        );
    }
    let dir = case_dir("repro07");
    const RET0: &str = "// mind: native_alloc = ret0\n";
    let user = |line: &str, size: u64| {
        format!(
            "{line}fn main() -> i64 {{\n    let p: i64 = __mind_alloc({size});\n    if p == 0 {{ return 1; }}\n    0\n}}\n"
        )
    };
    let (huge, gib, limit) = ((1u64 << 46) + 8, 1u64 << 30, Some(2u64 << 20));
    // name, source, address-space limit (KiB), exit status: a block gives 0, a returned 0 gives 1
    for (name, src, limit, want) in [
        ("small", user(RET0, 8), None, 0),
        ("past_arena", user(RET0, (768 << 20) + 8), limit, 0),
        ("huge", user(RET0, huge), None, 1),
        ("unmapped", user(RET0, gib), limit, 1),
    ] {
        assert_eq!(
            bounded_image(&dir, name, &src, limit),
            (Some(want), String::new()),
            "{name}"
        );
    }
    let stop = (Some(70), "error: native arena exhausted\n".to_string());
    let zeros = vec!["0"; 4096].join(", ");
    let array = |line: &str| {
        format!(
            "{line}fn main() -> i64 {{\n    let mut i: i64 = 0;\n    let mut sink: i64 = 0;\n    while i < 400000 {{\n        let a: [i64; 4096] = [{zeros}];\n        sink = sink + a[0];\n        i = i + 1;\n    }}\n    sink\n}}\n"
        )
    };
    for (name, src, limit) in [
        ("huge_noline", user("", huge), None),
        ("unmapped_noline", user("", gib), limit),
        ("array", array(RET0), limit),
        ("array_noline", array(""), limit),
    ] {
        assert_eq!(
            bounded_image(&dir, name, &src, limit),
            stop,
            "{name}: the image must stop"
        );
    }
}
