// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` runs the formatter written in MIND, and each form of the command gives what the
//! formatter in Rust gives.

use super::support::{MINDC, alone};
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Output, Stdio};

pub const OLD: &str = "fn  f( ){ g( 1 ) }";
pub const NEW: &str = "fn f() {\n    g(1)\n}\n";

/// `mindc fmt` in `dir`, with the variable of the compare mode and `text` as its stdin.
pub fn fmt(dir: &Path, args: &[&str], mode: Option<&str>, text: &str) -> Output {
    let mut child = start(dir, args, mode, |_| {});
    let mut stdin = child.stdin.take().expect("stdin");
    // A run that ends before it reads has closed the pipe.
    let _ = stdin.write_all(text.as_bytes());
    drop(stdin);
    child.wait_with_output().expect("wait")
}

pub fn start(
    dir: &Path,
    args: &[&str],
    mode: Option<&str>,
    set: impl FnOnce(&mut Command),
) -> std::process::Child {
    let mut cmd = Command::new(MINDC);
    cmd.arg("fmt").args(args).current_dir(dir);
    cmd.env_remove("MINDC_MIND_TOOLS");
    cmd.envs(mode.map(|m| ("MINDC_MIND_TOOLS", m)));
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    set(&mut cmd);
    cmd.spawn().expect("start mindc")
}

pub fn read(path: &Path) -> String {
    std::fs::read_to_string(path).expect("read")
}

/// Each file under `dir` with its text, in order.
fn files(dir: &Path) -> Vec<(String, String)> {
    let mut all = Vec::new();
    for entry in std::fs::read_dir(dir).expect("a folder") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            all.extend(files(&path));
        } else {
            all.push((path.display().to_string(), read(&path)));
        }
    }
    all.sort();
    all
}

/// Two width settings, a folder in a folder, a file that is no program, and one that is right.
fn project(dir: &Path) {
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    std::fs::create_dir_all(dir.join("sub/deep")).expect("a folder");
    let head = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n";
    write(
        "Mind.toml",
        &format!("{head}[mindcraft.format]\nindent_width = 2\n"),
    );
    write("a.mind", OLD);
    write("sub/right.mind", "let a = 1\n");
    write("sub/deep/b.mind", "let  b = 2 // note");
    write("sub/broken.mind", "let x = ;\n");
    write("sub/note.txt", OLD);
    write("-c.mind", OLD);
}

#[test]
fn each_form_of_the_command_gives_what_the_formatter_in_rust_gives() {
    let _alone = alone();
    let mut changed = 0;
    let forms: &[&[&str]] = &[
        &["--check", "."],
        &["--diff", "."],
        &["--check", "--diff", "--fix", "a.mind", "sub"],
        &["--fix", "sub", "a.mind"],
        &["a.mind", "sub/right.mind"],
        &["sub/right.mind"],
        &["--fix", "sub/note.txt", "--", "-c.mind"],
        &["--fix", "a.mind", "a.mind"],
        &["sub/broken.mind"],
        &["a.mind", "gone.mind"],
        &[""],
        &["--stdin"],
        &["--stdin", "a.mind"],
        &["--stdin", "--check"],
        &["--indent_width=7", "a.mind"],
    ];
    for form in forms {
        let run = |mode| {
            // The same path for both runs, because the messages name it.
            let dir = tempfile::tempdir().expect("tempdir");
            let place = dir.path().join("p");
            std::fs::create_dir(&place).expect("a folder");
            project(&place);
            let before = files(&place);
            let out = fmt(&place, form, mode, OLD);
            let name = dir.path().display().to_string();
            let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).replace(&name, "DIR");
            let after = files(&place);
            let is_changed = before != after;
            let after: Vec<_> = after
                .iter()
                .map(|(n, t)| (n.replace(&name, "DIR"), t.clone()))
                .collect();
            (
                (
                    out.status.code(),
                    text(&out.stdout),
                    text(&out.stderr),
                    after,
                ),
                is_changed,
            )
        };
        let (mind, is_changed) = run(None);
        let (rust, _) = run(Some("compare"));
        assert_eq!(mind, rust, "{form:?}");
        changed += usize::from(is_changed);
    }
    assert_eq!(changed, 4, "the forms that write");
    // No path: the current folder, with its whole path in the messages.
    let dir = tempfile::tempdir().expect("tempdir");
    project(dir.path());
    let out = fmt(dir.path(), &["--check"], None, "");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    let whole = dir.path().canonicalize().expect("a path").join("a.mind");
    assert!(
        err.contains(&format!("would reformat: {}\n", whole.display())),
        "{err}"
    );
    assert_eq!(
        out.stderr,
        fmt(dir.path(), &["--check"], Some("compare"), "").stderr
    );
}

#[test]
fn the_width_of_the_project_is_used() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    project(dir.path());
    let out = fmt(dir.path(), &["a.mind"], None, "");
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(read(&dir.path().join("a.mind")), NEW.replace("    ", "  "));
}

/// One form is refused by the formatter in MIND only. So this shows which formatter runs, and
/// that the comparison sees a difference.
#[test]
fn the_formatter_in_mind_is_the_one_that_runs() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    let source = "invariant i {\n    d: 5\" wide // note\n}\nlet  a = 1\n";
    std::fs::write(&file, source).expect("write");
    for (mode, words) in [
        (
            None,
            "a.mind: format error: 2:5: the value of the invariant field `d` has a `\"`",
        ),
        (
            Some("compare"),
            "the MIND tool `fmt.elf` differs from the formatter in Rust",
        ),
    ] {
        let out = fmt(dir.path(), &["a.mind"], mode, "");
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(err.contains(words), "{err}");
        assert_eq!(read(&file), source);
    }
}

#[test]
fn an_unknown_mode_is_an_error() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    std::fs::write(&file, OLD).expect("write");
    std::fs::create_dir(dir.path().join("empty")).expect("a folder");
    for form in [&["a.mind"][..], &["--check"], &["--stdin"], &["empty"]] {
        for mode in ["Compare", "", "rust", "0"] {
            let out = fmt(dir.path(), form, Some(mode), OLD);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.code(), Some(1), "{err}");
            assert!(
                err.contains("is not known here") && out.stdout.is_empty(),
                "{err}"
            );
        }
    }
    assert_eq!(read(&file), OLD);
}
