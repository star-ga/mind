// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` runs the formatter written in MIND, and each form of the command gives what the
//! formatter in Rust gives.

use super::support::{MINDC, alone, refuse_memory};
use libmind::build::native_bridge::tool::FMT;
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

/// The one valid form that the parser in MIND does not read yet: `invariant` as a name before a
/// name and a brace. The formatter in Rust does a run with such a file, so the user sees no
/// refusal. It writes the two statements that the line has on two lines, as 0.10.6 did. The
/// compare mode still names the difference.
#[test]
fn a_form_that_the_tool_does_not_read_yet_is_formatted() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path();
    let [unread, plain] = ["a.mind", "b.mind"].map(|name| path.join(name));
    let source =
        "fn f(invariant: i64, x: i64) -> i64 {\n    return invariant x { d: 1 }\n}\nlet  a = 1\n";
    let want = laid_out(source);
    let put = || {
        std::fs::write(&unread, source).expect("write");
        std::fs::write(&plain, "let  b = 1\n").expect("write");
    };
    put();
    let out = fmt(path, &["--check"], None, "");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(
        (out.status.code(), err.matches("would reformat").count()),
        (Some(1), 2),
        "{err}"
    );
    assert_eq!(read(&unread), source);
    let out = fmt(path, &["--fix"], None, "");
    assert_eq!(
        (out.status.code(), &out.stdout[..], &out.stderr[..]),
        (Some(0), &b"Formatted 2 files, 0 unchanged.\n"[..], &b""[..])
    );
    assert_eq!(
        (read(&unread), read(&plain)),
        (want.clone(), "let b = 1\n".to_string())
    );
    let out = fmt(path, &["--stdin"], None, source);
    assert_eq!(
        (out.status.code(), out.stdout),
        (Some(0), want.into_bytes())
    );
    put();
    let out = fmt(path, &["a.mind"], Some("compare"), "");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        err.contains("the MIND tool `fmt.elf` differs from the formatter in Rust"),
        "{err}"
    );
    assert_eq!(
        (out.status.code(), read(&unread)),
        (Some(1), source.to_string())
    );
    // Broken in Rust too: the refusal of the tool stays.
    let broken = "fn f() {\n    return invariant x { d: \"// }\n}\n";
    std::fs::write(&unread, broken).expect("write");
    let out = fmt(path, &["a.mind"], None, "");
    assert_eq!(
        (out.status.code(), read(&unread)),
        (Some(1), broken.to_string())
    );
}

/// The value of a `return` can stand on a later line, and both formatters write it on the line of the
/// `return`. In a function without a result the next line stays a statement of its own.
#[test]
fn a_return_keeps_its_value_on_a_later_line() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let [below, plain] = ["a.mind", "b.mind"].map(|name| dir.path().join(name));
    let table = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("examples/mindc_mind/testdata/native_line_end/ROWS.tsv");
    let table = read(&table);
    let rows: Vec<_> = table
        .lines()
        .filter(|row| row.starts_with("return."))
        .map(|row| row.splitn(3, '\t').collect::<Vec<_>>())
        .filter(|row| row[1] != "REFUSED")
        .collect();
    assert!(rows.len() >= 12, "positive control: {}", rows.len());
    let named = "fn f(returned: i64) -> i64 {\\n    return\\n    returned;\\n}";
    for row in rows.into_iter().chain([vec!["named", "", named]]) {
        let source = row[2].replace("\\n", "\n") + "\n";
        let want = libmind::fmt::format_source(&source, &Default::default()).expect("a program");
        assert!(!want.contains("return;"), "{}: {want}", row[0]);
        std::fs::write(&below, &source).expect("write");
        std::fs::write(&plain, OLD).expect("write");
        let out = fmt(dir.path(), &["."], None, "");
        assert_eq!(out.status.code(), Some(0), "{}", row[0]);
        let both = (read(&below), read(&plain));
        assert_eq!(both, (want.clone(), NEW.to_string()), "{}", row[0]);
        // The second run compares the formatter in MIND with the one in Rust.
        for mode in [None, Some("compare")] {
            let out = fmt(dir.path(), &["--stdin"], mode, &source);
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.code(), Some(0), "{}, {mode:?}: {err}", row[0]);
            assert_eq!(String::from_utf8_lossy(&out.stdout), want, "{}", row[0]);
        }
    }
    // No result, in each way to write that: the next line is no value.
    for (result, alias) in [
        ("", ""),
        (" -> ()", ""),
        (" -> unit", ""),
        (" -> U", "type U = ()\n"),
        (" -> U", "type U = unit\n"),
    ] {
        let source = format!("fn f(){result} {{\n    return\n    g()\n}}\n{alias}");
        let out = fmt(dir.path(), &["--stdin"], Some("compare"), &source);
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        assert_eq!(out.status.code(), Some(0), "{source}");
        assert!(text.contains("    return;\n    g()\n"), "{text}");
    }
}

fn laid_out(source: &str) -> String {
    source
        .replace("return invariant x", "return invariant;\n    x")
        .replace("let  a", "let a")
}

/// The same run with a file that both formatters refuse for a real reason: that file is named and
/// stays as it is, the other one is written, and the status is 1, as with the formatter in Rust.
#[test]
fn a_real_refusal_beside_the_form_that_is_not_read_yet_stays() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let [unread, broken] = ["a.mind", "b.mind"].map(|name| dir.path().join(name));
    let source =
        "fn f(invariant: i64, x: i64) -> i64 {\n    return invariant x { d: 1 }\n}\nlet  a = 1\n";
    std::fs::write(&unread, source).expect("write");
    std::fs::write(&broken, "fn f( {\n").expect("write");
    let out = fmt(dir.path(), &["--fix"], None, "");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(
        (out.status.code(), &out.stdout[..]),
        (Some(1), &b"Formatted 1 file, 0 unchanged.\n"[..]),
        "{err}"
    );
    assert!(
        err.lines().count() == 1 && err.contains("b.mind: format error: "),
        "{err}"
    );
    assert_eq!(
        (read(&unread), read(&broken)),
        (laid_out(source), "fn f( {\n".to_string())
    );
}

/// No tracked file takes the way above. A file that does is a gap of the parser in MIND: repair
/// tools/front, do not raise the number.
#[test]
fn no_tracked_file_is_left_to_the_formatter_in_rust() {
    let _alone = alone();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("git")
        .args(["grep", "-lwF", "invariant", "--", "*.mind"])
        .current_dir(root)
        .output()
        .expect("git");
    let files = String::from_utf8(out.stdout).expect("names");
    assert!(files.lines().count() > 20, "positive control: {files}");
    let left = files.lines().filter(|file| {
        let text = read(&root.join(file));
        let out = FMT
            .filter(
                &["--indent_width=4".into(), "--stdin".into()],
                text.as_bytes(),
            )
            .expect("the tool runs");
        String::from_utf8_lossy(&out.2).contains("opens a block; it is none here")
    });
    assert_eq!(left.collect::<Vec<_>>(), Vec::<&str>::new());
}

/// The bare value of a field can have a `"` with a `}` or a `//` behind it. The file is written,
/// and the compare mode sees no difference.
#[test]
fn a_quote_in_the_free_text_of_a_field_is_no_reason_to_refuse() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    for block in [
        "invariant i{d:5\"}\n",
        "invariant i {\n    d: 5\" wide // note\n}\n",
        "invariant i {\n    d: 5\" // } \"\n}\n",
        "invariant i {\n    d: x \"http://a\" b\n}\n",
    ] {
        for mode in [None, Some("compare")] {
            std::fs::write(&file, format!("{block}let  a = 1\n")).expect("write");
            let out = fmt(dir.path(), &["a.mind"], mode, "");
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.code(), Some(0), "{err}");
            assert_eq!(read(&file), format!("{block}let a = 1\n"));
        }
    }
}

/// With no tool the formatter in Rust also leaves a file alone whose write did not end: the file
/// itself can be cut. The words are those of the tool.
#[test]
fn a_kept_text_stops_the_formatter_in_rust_too() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let name = |name: &str| dir.path().join(name);
    std::fs::create_dir(name("sub")).expect("a folder");
    std::fs::write(name("sub/a.mind"), "fn  f( ){ }\n").expect("write");
    std::fs::write(name("sub/.a.mind.fmt-keep"), NEW).expect("write");
    std::os::unix::fs::symlink("sub/a.mind", name("link.mind")).expect("a link");
    let paths = ["b.mind", "link.mind", "sub/a.mind"];
    let run = |temp: Option<&Path>| {
        std::fs::write(name("b.mind"), OLD).expect("write");
        let child = start(dir.path(), &paths, None, |cmd| {
            if let Some(temp) = temp {
                cmd.env("TMPDIR", temp);
                refuse_memory(cmd);
            }
        });
        let out = child.wait_with_output().expect("wait");
        assert_eq!(read(&name("sub/a.mind")), "fn  f( ){ }\n");
        assert_eq!(read(&name("b.mind")), NEW);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        (out.status.code(), err)
    };
    let (code, tool) = run(None);
    assert!(
        code == Some(1) && tool.matches("a write of this file did not end").count() == 2,
        "{tool}"
    );
    let (code, rust) = run(Some(&name("gone")));
    let rest = rust.split_once('\n').map(|(_, rest)| rest);
    assert_eq!((code, rest), (Some(1), Some(&tool[..])), "{rust}");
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
