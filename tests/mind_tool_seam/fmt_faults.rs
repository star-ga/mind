// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` when its tool does not start or does not end by itself: an error, never the
//! formatter in Rust in its place, and each file holds its old text or its new text.

use super::fmt::{NEW, OLD, fmt, read, start};
use super::support::{alone, build, refuse_memory, row};
use libmind::build::native_bridge::tool::{FMT, Tool};
use std::io::{Read as _, Write as _};
use std::os::unix::process::CommandExt as _;
use std::path::Path;
use std::process::Command;

/// The process that `cmd` starts, and each one after it, has this limit.
fn limit(cmd: &mut Command, what: libc::__rlimit_resource_t, most: u64) {
    let value = libc::rlimit {
        rlim_cur: most,
        rlim_max: most,
    };
    // SAFETY: `setrlimit` is async-signal-safe.
    unsafe {
        cmd.pre_exec(move || match libc::setrlimit(what, &value) {
            0 => Ok(()),
            _ => Err(std::io::Error::last_os_error()),
        })
    };
}

#[test]
fn a_start_that_fails_is_an_error_and_changes_nothing() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    std::fs::write(&file, OLD).expect("write");
    let gone = dir.path().join("no such folder");
    let open = dir.path().join("open");
    std::fs::create_dir(&open).expect("a folder");
    let mode = std::os::unix::fs::PermissionsExt::from_mode(0o777);
    std::fs::set_permissions(&open, mode).expect("chmod");
    // The image needs 1 GiB for its arena.
    let little_memory = |cmd: &mut Command| limit(cmd, libc::RLIMIT_AS, 600 << 20);
    let cases = [
        (&gone, false, "no such folder"),
        (&open, false, "each user can write to it"),
        (&dir.path().to_path_buf(), true, "terminated by signal"),
    ];
    for form in [
        &["a.mind"][..],
        &["--check", "a.mind"],
        &["--fix", "."],
        &["--stdin"],
    ] {
        for (temp, has_little, words) in cases {
            let mut child = start(dir.path(), form, None, |cmd| {
                cmd.env("TMPDIR", temp);
                refuse_memory(cmd);
                if has_little {
                    little_memory(cmd);
                }
            });
            let mut stdin = child.stdin.take().expect("stdin");
            let _ = stdin.write_all(OLD.as_bytes());
            drop(stdin);
            let out = child.wait_with_output().expect("wait");
            let err = String::from_utf8_lossy(&out.stderr).into_owned();
            assert_eq!(out.status.code(), Some(1), "{form:?}: {err}");
            let head = "error[fmt]: the MIND tool `fmt.elf` did n";
            assert!(err.starts_with(head) && err.contains(words), "{err}");
            assert!(out.stdout.is_empty() && err.lines().count() == 1, "{err}");
            assert_eq!(read(&file), OLD, "{form:?}");
        }
    }
    // Positive control: with a good folder the same command works.
    assert_eq!(
        fmt(dir.path(), &["a.mind"], None, "").status.code(),
        Some(0)
    );
    assert_eq!(read(&file), NEW);
}

/// `Tool::command` accepts 0, 1 and 2 only.
#[test]
fn another_exit_status_or_a_signal_is_an_error() {
    let _alone = alone();
    let run = |body: &str| {
        let image = build(&format!("fn main() -> i64 {{\n    {body}\n}}\n"));
        let manifest = row("t.elf", &image);
        let tool = Tool {
            file: "t.elf",
            image: &image,
            manifest: &manifest,
            seconds: 1,
            answer_bytes: 1,
        };
        tool.command(&[], None)
    };
    for code in 0..=2 {
        assert_eq!(run(&code.to_string()), Ok(code));
    }
    // Its environment is empty: a read of it gives 0 bytes.
    let read_environment = "let p: String = \"/proc/self/environ\";
    let fd: i64 = __mind_sys_openat(0 - 100, p.addr, 0, 0);
    __mind_read(fd, __mind_alloc(64), 1, 0 - 1)";
    assert_eq!(run(read_environment), Ok(0));
    for (body, words) in [
        ("3", "exited with status 3"),
        ("255", "exited with status 255"),
        ("__mind_load_i64(8)", "signal 11 (SIGSEGV)"),
    ] {
        let err = run(body).expect_err(body);
        assert!(err.contains(words) && err.contains("`t.elf`"), "{err}");
    }
}

/// The process that `mindc` started, when it runs the image. The parent is the second word behind
/// the name in `/proc/<pid>/stat`.
fn tool_of(parent: u32) -> i32 {
    for _ in 0..6000 {
        for entry in std::fs::read_dir("/proc").expect("/proc").flatten() {
            let folder = entry.path();
            let stat = std::fs::read_to_string(folder.join("stat")).unwrap_or_default();
            let behind = stat.rsplit_once(") ").map_or("", |(_, behind)| behind);
            if behind.split(' ').nth(1) != Some(&parent.to_string()) {
                continue;
            }
            let image = std::fs::read_link(folder.join("exe")).unwrap_or_default();
            let image = image.to_string_lossy();
            if image.contains("memfd:mind-tool") || image.contains("mindc-native-seed-") {
                return entry
                    .file_name()
                    .to_string_lossy()
                    .parse()
                    .expect("a number");
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    panic!("the tool did not start");
}

#[test]
fn a_tool_that_is_killed_is_an_error_and_the_tool_ends_with_mindc() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    // From the temporary folder, so that the test sees what a kill leaves there.
    let set = |cmd: &mut Command| {
        cmd.env("TMPDIR", dir.path());
        refuse_memory(cmd);
    };
    let waits = || start(dir.path(), &["--stdin"], None, set);
    for (signal, words) in [
        (libc::SIGKILL, "signal 9 (SIGKILL)"),
        (libc::SIGSEGV, "SIGSEGV"),
    ] {
        let mut child = waits();
        let stdin = child.stdin.take();
        let tool = tool_of(child.id());
        // SAFETY: the process is a child of `mindc`, which has not reaped it.
        assert_eq!(unsafe { libc::kill(tool, signal) }, 0);
        let out = child.wait_with_output().expect("wait");
        drop(stdin);
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(
            err.contains(words) && err.contains("did not come to its end"),
            "{err}"
        );
        assert!(out.stdout.is_empty());
    }
    // The folder of the image goes away while the tool runs. So when `mindc` is killed, nothing
    // stays in the temporary folder, and the tool ends although its stdin is open.
    let mut child = waits();
    let stdin = child.stdin.take();
    let tool = tool_of(child.id());
    let runs = || Path::new(&format!("/proc/{tool}/exe")).exists();
    let left = || std::fs::read_dir(dir.path()).expect("read").count();
    until(|| left() == 0);
    assert!(runs() && left() == 0);
    let mut stdout = child.stdout.take().expect("stdout");
    child.kill().expect("kill");
    child.wait().expect("wait");
    until(|| !runs());
    assert!(!runs(), "the tool goes on without mindc");
    drop(stdin);
    let mut text = String::new();
    stdout.read_to_string(&mut text).expect("read");
    assert!(text.is_empty() && left() == 0);
}

/// Wait until `done`, 60 s at most.
fn until(done: impl Fn() -> bool) {
    let start = std::time::Instant::now();
    while !done() && start.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn a_caller_that_ignores_the_end_of_children_gets_the_status() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(dir.path().join("a.mind"), OLD).expect("write");
    let run = |form: &[&str]| {
        let child = start(dir.path(), form, None, |cmd| {
            // SAFETY: `signal` is async-signal-safe.
            unsafe {
                cmd.pre_exec(|| {
                    libc::signal(libc::SIGCHLD, libc::SIG_IGN);
                    Ok(())
                })
            };
        });
        child.wait_with_output().expect("wait").status.code()
    };
    assert_eq!(run(&["--check", "a.mind"]), Some(1));
    assert_eq!(run(&["a.mind"]), Some(0));
    assert_eq!(run(&["--check", "a.mind"]), Some(0));
}

#[test]
fn a_reader_that_goes_away_is_an_error() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let long: String = (0..20_000).map(|i| format!("let  a{i} = 1\n")).collect();
    std::fs::write(dir.path().join("a.mind"), &long).expect("write");
    let mut child = start(dir.path(), &["--diff", "a.mind"], None, |_| {});
    drop(child.stdout.take());
    let out = child.wait_with_output().expect("wait");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.code() == Some(1) && err.contains("SIGPIPE"),
        "{err}"
    );
}

#[test]
fn a_write_that_fails_keeps_the_old_text() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    let huge: String = (0..80_000).map(|i| format!("let  a{i} = 1\n")).collect();
    std::fs::write(&file, &huge).expect("write");
    // The image fits under the limit and the new text does not.
    let most = 700 << 10;
    assert!(FMT.image.len() < most && huge.len() > most + 80_000);
    let child = start(dir.path(), &["a.mind"], None, |cmd| {
        limit(cmd, libc::RLIMIT_FSIZE, most as u64);
        // SAFETY: `signal` is async-signal-safe.
        unsafe {
            cmd.pre_exec(|| {
                libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
                Ok(())
            })
        };
    });
    let out = child.wait_with_output().expect("wait");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("a.mind: cannot write: "), "{err}");
    assert!(read(&file) == huge, "the old text");
    let left = std::fs::read_dir(dir.path()).expect("read").count();
    assert_eq!(left, 1, "no temporary file stays");
}
