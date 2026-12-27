// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The place that an image starts from: memory, so that `mindc fmt` needs no temporary folder,
//! or a folder. And the environment of the started process.

use super::fmt::{NEW, OLD, read, start};
use super::support::{MINDC, ROOT, alone, refuse_memory, script};
use libmind::build::native_bridge::tool::FMT;
use std::os::unix::fs::PermissionsExt as _;
use std::path::Path;
use std::process::{Command, Output};

#[test]
fn only_this_user_can_open_the_folder_of_a_started_image() {
    let _alone = alone();
    let mode = "cat >/dev/null; stat -c 'folder %a' \"${0%/*}\" >&2";
    let err = script(mode, 60, 4096).expect_err("text on stderr");
    assert!(err.contains("folder 700"), "{err}");
    let err = script("cat >/dev/null; stat -c 'image %a' \"$0\" >&2", 60, 4096);
    let err = err.expect_err("text on stderr");
    assert!(err.contains("image 700"), "{err}");
}

#[test]
fn the_environment_of_a_tool_is_empty() {
    let _alone = alone();
    let count = "echo \"environment $(wc -c </proc/$$/environ)\" >&2";
    // Positive control: the same command sees the environment of a process that has one.
    let sh = Command::new("/bin/sh").args(["-c", count]).output();
    let sh = String::from_utf8(sh.expect("sh").stderr).expect("UTF-8");
    assert!(sh.starts_with("environment ") && !sh.contains("environment 0\n"));
    let err = script(&format!("cat >/dev/null; {count}"), 60, 4096).expect_err("text");
    assert!(err.ends_with("environment 0"), "{err}");
}

/// One command in a new project, with `temp` as its temporary folder.
fn mindc(args: &str, mode: Option<&str>, temp: &str, dir: &Path) -> Output {
    let mut cmd = Command::new(MINDC);
    cmd.args(args.split(' ')).current_dir(dir);
    cmd.env("TMPDIR", temp).env_remove("MINDC_MIND_TOOLS");
    cmd.envs(mode.map(|m| ("MINDC_MIND_TOOLS", m)));
    // A tool starts from the folder only when the system refuses a memory file.
    refuse_memory(&mut cmd);
    cmd.output().expect("start mindc")
}

#[test]
fn an_image_starts_only_from_a_temporary_folder_that_is_safe() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let source = "fn main() -> i64 {\n    0\n}\n";
    std::fs::write(dir.path().join("f.mind"), source).expect("write");
    let temp = dir.path().join("temp");
    std::fs::create_dir(&temp).expect("a folder");
    let name = temp.to_str().expect("UTF-8");
    let set = |path: &Path, mode| {
        let mode = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(path, mode).expect("chmod");
    };
    // The compiler seed, then a tool.
    let build = |temp: &str| {
        mindc(
            "build f.mind --backend native --out f.elf",
            None,
            temp,
            dir.path(),
        )
    };
    let check = |temp: &str| mindc("check f.mind", Some("compare"), temp, dir.path());
    let built = dir.path().join("f.elf");
    let refused = |out: Output, code: i32| {
        let err = String::from_utf8(out.stderr).expect("UTF-8");
        assert_eq!(out.status.code(), Some(code), "{err}");
        for part in ["the temporary folder", "sticky bit", "TMPDIR", "chmod +t"] {
            assert!(err.contains(part), "{err}");
        }
        err
    };
    for mode in [0o777, 0o707, 0o757] {
        set(&temp, mode);
        for err in [refused(build(name), 2), refused(check(name), 1)] {
            assert!(
                err.contains(name) && err.contains(&format!("{mode:o}")),
                "{err}"
            );
        }
        assert!(!built.exists(), "mode {mode:o}");
        let left = std::fs::read_dir(&temp).expect("read").count();
        assert_eq!(left, 0, "mode {mode:o}");
    }
    // An empty path is the current folder.
    set(dir.path(), 0o777);
    refused(build(""), 2);
    set(dir.path(), 0o700);
    // A shared folder with the sticky bit, and folders of this user. Each run removes its files.
    let works = |temp: &Path, mode: u32| {
        for out in [build(name_of(temp)), check(name_of(temp))] {
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.code(), Some(0), "mode {mode:o}: {err}");
        }
        std::fs::remove_file(&built).expect("the image of f.mind");
        let left = std::fs::read_dir(temp).expect("read").count();
        assert_eq!(left, 0, "mode {mode:o}");
    };
    for mode in [0o1777, 0o700, 0o755] {
        set(&temp, mode);
        works(&temp, mode);
    }
    // A folder above the temporary folder, and a link to that place. The text names both.
    let inner = temp.join("inner");
    std::fs::create_dir(&inner).expect("a folder");
    let link = dir.path().join("link");
    std::os::unix::fs::symlink(&inner, &link).expect("a link");
    set(&inner, 0o700);
    set(&temp, 0o777);
    for way in [&inner, &link] {
        for err in [
            refused(build(name_of(way)), 2),
            refused(check(name_of(way)), 1),
        ] {
            let parts = [
                format!("the folder '{name}'"),
                format!("'{}'", way.display()),
            ];
            assert!(parts.iter().all(|p| err.contains(p)), "{err}");
        }
    }
    set(&temp, 0o1777);
    works(&inner, 0o700);
    works(&link, 0o700);
}

fn name_of(folder: &Path) -> &str {
    folder.to_str().expect("UTF-8")
}

/// Another owner and another group: only root can make such a folder, so another user has the
/// unit tests of the rule only.
#[test]
fn a_folder_of_another_user_or_group_is_refused() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("f.mind"), "fn main() -> i64 {\n    0\n}\n").expect("write");
    let temp = dir.path().join("temp");
    let deep = temp.join("deep");
    std::fs::create_dir_all(&deep).expect("a folder");
    let set = |mode| {
        let mode = std::fs::Permissions::from_mode(mode);
        std::fs::set_permissions(&temp, mode).expect("chmod");
    };
    let chown = |user, group| std::os::unix::fs::chown(&temp, Some(user), Some(group));
    if chown(12345, 0).is_err() {
        eprintln!("not root: the folder of another user is not tried here");
        return;
    }
    let refused = |words: &str| {
        for way in [&temp, &deep] {
            let out = mindc("check f.mind", Some("compare"), name_of(way), dir.path());
            let err = String::from_utf8(out.stderr).expect("UTF-8");
            assert_eq!(out.status.code(), Some(1), "{err}");
            let folder = format!("folder '{}'", temp.display());
            assert!(err.contains(words) && err.contains(&folder), "{err}");
        }
    };
    for mode in [0o700, 0o755, 0o1777] {
        set(mode);
        refused("belongs to another user, not to root and not to you");
    }
    chown(0, 12345).expect("chown");
    set(0o775);
    refused("has mode 775: the group 12345 can write to it");
    // The same folder with no write permission for that group, and with the sticky bit.
    for mode in [0o755, 0o1775] {
        set(mode);
        let out = mindc("check f.mind", Some("compare"), name_of(&temp), dir.path());
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(0), "mode {mode:o}: {err}");
    }
}

/// `mindc fmt a.mind` in `dir` on a new copy of the old text.
fn format_a(dir: &Path, set: impl FnOnce(&mut Command)) -> Output {
    std::fs::write(dir.join("a.mind"), OLD).expect("write");
    let child = start(dir, &["a.mind"], None, set);
    child.wait_with_output().expect("wait")
}

#[test]
fn a_tool_needs_no_temporary_folder() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let none = dir.path().join("no such folder");
    let out = format_a(dir.path(), |cmd| {
        cmd.env("TMPDIR", &none);
    });
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(0), "{err}");
    assert_eq!(read(&dir.path().join("a.mind")), NEW);
    // With both ways closed the formatter in Rust does the run, and the text names both.
    let out = format_a(dir.path(), |cmd| {
        cmd.env("TMPDIR", &none);
        refuse_memory(cmd);
    });
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(0), "{err}");
    let words = ["no such folder", "not from memory:", "os error 1"];
    assert!(words.iter().all(|w| err.contains(w)), "{err}");
    assert_eq!(read(&dir.path().join("a.mind")), NEW);
    // A system that refuses memory files still has the folder.
    let out = format_a(dir.path(), |cmd| {
        cmd.env("TMPDIR", dir.path());
        refuse_memory(cmd);
    });
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(read(&dir.path().join("a.mind")), NEW);
}

#[path = "../../build_support/pins.rs"]
mod pins;

/// The rule of `build.rs`: a stored image that is not its row stops the build of `mindc`.
#[test]
fn a_folder_of_images_is_right_only_when_each_file_is_its_row() {
    let dir = tempfile::tempdir().expect("tempdir");
    let from = Path::new(ROOT).join("tools/mind");
    for name in ["MANIFEST.txt", FMT.file, "trailing_whitespace.elf"] {
        std::fs::copy(from.join(name), dir.path().join(name)).expect(name);
    }
    let found = pins::pinned_files(dir.path()).expect("the stored images");
    let names: Vec<&str> = found.iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, [FMT.file, "trailing_whitespace.elf"]);
    let place = dir.path().join("trailing_whitespace.elf");
    let right = std::fs::read(&place).expect("read");
    let mut wrong = right.clone();
    wrong[right.len() / 2] ^= 1;
    std::fs::write(&place, wrong).expect("write");
    let why = pins::pinned_files(dir.path()).expect_err("one byte differs");
    assert!(
        why.contains("trailing_whitespace.elf is not the file"),
        "{why}"
    );
    std::fs::write(&place, right).expect("write");
    std::fs::write(dir.path().join("new.elf"), "x").expect("write");
    let why = pins::pinned_files(dir.path()).expect_err("no row");
    assert!(why.contains("new.elf has no row"), "{why}");
}
