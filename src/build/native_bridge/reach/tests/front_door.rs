// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The whole bridge, with the cut and with the switch. A build can end its process, so each one has a
//! process of its own: this test program, which runs [`one_build`] alone.
//!
//! These tests go with the repair: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).

use super::*;

const SOURCE: &str = "REACH_TEST_SOURCE";
const OUT: &str = "REACH_TEST_OUT";
/// How the line of the report begins.
const REPORT: &str = "native: std functions that the program can not reach: ";

/// One build of the file `REACH_TEST_SOURCE`. Without the variable there is nothing to build.
#[test]
#[ignore = "one build for `the_bridge_gives_one_program_with_and_without_the_cut`"]
fn one_build() {
    let Some((source, out)) = std::env::var(SOURCE).ok().zip(std::env::var(OUT).ok()) else {
        return;
    };
    super::super::super::run_native_build(&super::super::super::NativeRequest {
        paths: &[source],
        out: Some(&out),
        emit: None,
        target: None,
        package: None,
        workspace_root: false,
        optimize: Some(crate::project::OptimizeLevel::Release),
        native_opt: None,
        profile: "default",
        verbose: true,
        no_cache: true,
    });
}

/// The status, the messages and the program of a build of `source`.
fn build(folder: &Path, source: &str, cut: bool) -> (Option<i32>, String, Option<Vec<u8>>) {
    let (path, out) = (folder.join("main.mind"), folder.join("program"));
    std::fs::write(&path, source).expect("write the source");
    let _ = std::fs::remove_file(&out);
    let mut command =
        crate::project::child_env::command(std::env::current_exe().expect("this program"));
    let name = format!("{}::one_build", module_path!());
    let name = name.split_once("::").expect("a path").1;
    command
        .args([name, "--exact", "--ignored", "--nocapture"])
        .env(SOURCE, &path)
        .env(OUT, &out)
        .env(
            "MINDC_STD_DIR",
            Path::new(env!("CARGO_MANIFEST_DIR")).join("std"),
        )
        .env_remove(SWITCH);
    if !cut {
        command.env(SWITCH, "off");
    }
    let run = command.output().expect("run this program");
    let words = String::from_utf8_lossy(&run.stderr).into_owned();
    (run.status.code(), words, std::fs::read(&out).ok())
}

/// With the switch the bridge is the old one. Without it each word, the status and the program are the
/// same, and `verbose` has one line more, with no second run that the cut made necessary.
#[test]
#[ignore = "needs a compiler that builds the std of this tree: MINDC_NATIVE_ELF"]
fn the_bridge_gives_one_program_with_and_without_the_cut() {
    let folder = tempfile::tempdir().expect("a folder");
    let fixture = |name: &str| file(&format!("tests/fixtures/native_lane_std/{name}.mind"));
    let mut built = 0;
    for source in [
        fixture("sha256_empty"),
        "fn main() -> i64 { let mut v: array<i64> = [1, 2]; v.push(5); return v.len(); }\n"
            .to_string(),
        format!(
            "fn string_len(x: i64) -> i64 {{ return x; }}\n{}",
            gives("string_len(a[0])")
        ),
        "// sha256\nfn main() -> i64 { print(\"sha256\"); return 0; }\n".to_string(),
        "fn main() -> i64 {\n    let s: String = \"ab\";\n    return s * 2;\n}\n".to_string(),
        format!("import std.string as s;\n{}", gives("a[0]")),
    ] {
        let whole = build(folder.path(), &source, false);
        let mut cut = build(folder.path(), &source, true);
        assert!(!whole.1.contains(REPORT), "the switch: {}", whole.1);
        let (report, words): (Vec<&str>, Vec<&str>) =
            cut.1.lines().partition(|line| line.starts_with(REPORT));
        assert!(
            report.iter().all(|line| line.ends_with(" text: 0")),
            "{report:?}"
        );
        built += report.len();
        cut.1 = words.iter().map(|line| format!("{line}\n")).collect();
        assert_eq!((whole.0, &whole.1), (cut.0, &cut.1), "{source}");
        assert!(whole.2 == cut.2, "the program of {source}");
    }
    assert!(built > 3, "the control: {built} builds came to a cut text");
}
