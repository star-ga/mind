// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check` runs the tool only on request, and a tool that fails is an error.

use super::support::{MINDC, ROOT, alone, refuse_memory};
use std::path::Path;
use std::process::{Command, Output};

/// `mindc check` on two files, with the mode and the temporary folder of the call.
fn check(mode: Option<&str>, tmp: &Path, extra: &[&str]) -> Output {
    let mut cmd = Command::new(MINDC);
    cmd.current_dir(Path::new(ROOT).join("tests/mindcraft/lint"));
    cmd.args(["check", "--no-fmt"]).args(extra);
    cmd.args(["trailing_ws_clean.mind", "trailing_ws_dirty.mind"]);
    cmd.env("TMPDIR", tmp).env_remove("MINDC_MIND_TOOLS");
    if let Some(mode) = mode {
        cmd.env("MINDC_MIND_TOOLS", mode);
    }
    // From the temporary folder, so that a folder that is not there stops the tool.
    refuse_memory(&mut cmd);
    cmd.output().expect("start mindc")
}

#[test]
fn the_check_command_compares_only_on_request() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let gone = dir.path().join("no such folder");
    let plain = check(None, dir.path(), &[]);
    let text = String::from_utf8_lossy(&plain.stdout).into_owned();
    assert!(text.contains("[lint::trailing_whitespace]"), "{text}");
    let same = |other: &Output| {
        (&other.status, &other.stdout, &other.stderr)
            == (&plain.status, &plain.stdout, &plain.stderr)
    };
    assert!(same(&check(Some("compare"), dir.path(), &[])));
    // No folder to unpack in: a call that starts a tool fails, a call that starts none does not.
    assert!(same(&check(None, &gone, &[])));
    let stopped = check(Some("compare"), &gone, &[]);
    let err = String::from_utf8_lossy(&stopped.stderr).into_owned();
    assert_eq!(stopped.status.code(), Some(1), "{err}");
    assert!(
        err.contains("`trailing_whitespace.elf` gave no answer"),
        "{err}"
    );
    let no_lint = check(Some("compare"), &gone, &["--no-lint"]);
    assert_eq!(no_lint.status.code(), Some(0));
}

#[test]
fn an_unknown_mode_is_an_error_in_every_case() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let dirty = "fn main() -> i64 {\n    0   \n}\n";
    std::fs::create_dir_all(dir.path().join("empty")).expect("a folder");
    std::fs::write(dir.path().join("f.mind"), dirty).expect("write");
    let run = |args: &str, mode: Option<&str>| {
        let mut cmd = Command::new(MINDC);
        cmd.args(args.split(' ')).current_dir(dir.path());
        cmd.env_remove("MINDC_MIND_TOOLS");
        cmd.envs(mode.map(|m| ("MINDC_MIND_TOOLS", m)));
        cmd.output().expect("start mindc")
    };
    // Positive control: with no variable a folder with no source is no error.
    for args in ["check empty", "check --fix empty"] {
        assert_eq!(run(args, None).status.code(), Some(0), "{args}");
    }
    for args in [
        "check f.mind",
        "check --no-lint f.mind",
        "check --fix f.mind",
        "check --fix --no-lint f.mind",
        "check --reporter json --no-lint f.mind",
        "check empty",
        "check --fix empty",
    ] {
        for mode in ["Compare", "", "0", "compare "] {
            let out = run(args, Some(mode));
            let text = [out.stdout, out.stderr].concat();
            let text = String::from_utf8_lossy(&text).into_owned();
            assert_eq!(out.status.code(), Some(1), "{args}, `{mode}`: {text}");
            assert!(
                text.contains("is not known here"),
                "{args}, `{mode}`: {text}"
            );
        }
    }
    let after = std::fs::read_to_string(dir.path().join("f.mind")).expect("read");
    assert_eq!(after, dirty, "a refused --fix changed the file");
}

#[test]
fn check_fix_compares_too_and_fails_when_the_tool_does_not_run() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("fix_me.mind");
    let dirty = "fn add(a: i64, b: i64) -> i64 {\n    a + b   \n}\n";
    let fix = |mode: Option<&str>, tmp: &Path| {
        std::fs::write(&file, dirty).expect("write");
        let mut cmd = Command::new(MINDC);
        cmd.args(["check", "--fix"]).arg(&file).env("TMPDIR", tmp);
        cmd.env_remove("MINDC_MIND_TOOLS");
        cmd.envs(mode.map(|m| ("MINDC_MIND_TOOLS", m)));
        refuse_memory(&mut cmd);
        let out = cmd.output().expect("start mindc");
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        let text = std::fs::read_to_string(&file).expect("read");
        (out.status.code(), text == dirty, err)
    };
    let gone = dir.path().join("no such folder");
    assert_eq!(fix(None, &gone), (Some(0), false, String::new()));
    assert_eq!(
        fix(Some("compare"), dir.path()),
        (Some(0), false, String::new())
    );
    let (code, unchanged, err) = fix(Some("compare"), &gone);
    assert!(code == Some(1) && unchanged, "{err}");
    assert!(err.contains("gave no answer"), "{err}");
}
