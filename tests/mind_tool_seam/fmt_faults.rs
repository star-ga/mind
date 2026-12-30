// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` when its tool does not start or does not end by itself: the formatter in Rust does
//! the run, unless the user stopped it, and each file holds its old text or its new text.

use super::fmt::{NEW, OLD, fmt, read, start};
use super::support::{alone, refuse_memory};
#[cfg(feature = "cross-module-imports")]
use super::support::{build_stored, row};
use libmind::build::native_bridge::tool::FMT;
#[cfg(feature = "cross-module-imports")]
use libmind::build::native_bridge::tool::{NoAnswer, Tool};
use std::io::Write as _;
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

/// What the user reads of a tool that did not get its memory.
const NO_MEMORY: &str = "it exited with status 70 (cannot reserve 1153 MiB of memory). Its memory can \
                         have ended: it needs about 1.2 GiB of address space (`ulimit -v`)";

/// The tool has no place to start from, or not the memory that it needs. The formatter in Rust
/// does the run then, as each `mindc fmt` before 0.10.7 did.
#[test]
fn a_tool_that_does_not_start_leaves_the_run_to_the_formatter_in_rust() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let file = dir.path().join("a.mind");
    let open = dir.path().join("open");
    std::fs::create_dir(&open).expect("a folder");
    let mode = std::os::unix::fs::PermissionsExt::from_mode(0o777);
    std::fs::set_permissions(&open, mode).expect("chmod");
    let gone = dir.path().join("no such folder");
    // The image reserves 1,153 MiB for its heap and its stack. Without them it says so and ends.
    let little_memory = |cmd: &mut Command| limit(cmd, libc::RLIMIT_AS, 600 << 20);
    // The temporary folder, no memory file, little memory, and the words of the reason.
    let cases = [
        (gone.as_path(), true, false, "no such folder"),
        (Path::new("no/folder"), true, false, "no/folder"),
        (&open, true, false, "each user can write to it"),
        (dir.path(), true, true, NO_MEMORY),
        (dir.path(), false, true, NO_MEMORY),
    ];
    for form in [
        &["a.mind"][..],
        &["--check", "a.mind"],
        &["--diff", "a.mind"],
        &["--fix", "."],
        &["--stdin"],
    ] {
        std::fs::write(&file, OLD).expect("write");
        let want = fmt(dir.path(), form, Some("compare"), OLD);
        let after = read(&file);
        for (temp, is_refused, has_little, words) in cases {
            std::fs::write(&file, OLD).expect("write");
            let mut child = start(dir.path(), form, None, |cmd| {
                cmd.env("TMPDIR", temp);
                if is_refused {
                    refuse_memory(cmd);
                }
                if has_little {
                    little_memory(cmd);
                }
            });
            let mut stdin = child.stdin.take().expect("stdin");
            let _ = stdin.write_all(OLD.as_bytes());
            drop(stdin);
            let out = child.wait_with_output().expect("wait");
            let err = rest_after_warning(&out.stderr, words);
            assert_eq!(
                (out.status, out.stdout, err.as_bytes()),
                (want.status, want.stdout.clone(), &want.stderr[..]),
                "{form:?}, {words}"
            );
            assert_eq!(read(&file), after, "{form:?}, {words}");
        }
    }
    // In the compare mode a tool that gives no answer stays an error.
    std::fs::write(&file, OLD).expect("write");
    let child = start(dir.path(), &["a.mind"], Some("compare"), little_memory);
    let out = child.wait_with_output().expect("wait");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.code() == Some(1)
            && err.contains("exited with status 70")
            && err.contains("error: cannot reserve 1153 MiB of memory"),
        "{err}"
    );
    assert_eq!(
        (read(&file), err.contains("warning[fmt]")),
        (OLD.to_string(), false)
    );
    // Positive control: with a good folder there is no such line.
    let out = fmt(dir.path(), &["a.mind"], None, "");
    assert_eq!((out.status.code(), &out.stderr[..]), (Some(0), &b""[..]));
    assert_eq!(read(&file), NEW);
}

/// The one line that says why the formatter in Rust does the run, and what stands behind it.
fn rest_after_warning(stderr: &[u8], words: &str) -> String {
    let err = String::from_utf8_lossy(stderr).into_owned();
    let (line, rest) = err.split_once('\n').expect("a line");
    let head = "warning[fmt]: the MIND tool `fmt.elf` did n";
    let end = "The formatter in Rust does the whole run";
    assert!(
        line.starts_with(head) && line.ends_with(end) && line.contains(words),
        "{err}"
    );
    rest.to_string()
}

/// `Tool::command` accepts 0, 1 and 2 only.
#[cfg(feature = "cross-module-imports")]
#[test]
fn another_exit_status_or_a_signal_is_no_answer() {
    let _alone = alone();
    let run = |body: &str| {
        let image = build_stored(&format!("fn main() -> i64 {{\n    {body}\n}}\n"));
        let manifest = row("t.elf", &image);
        let tool = Tool {
            file: "t.elf",
            image: &image,
            manifest: &manifest,
            seconds: 1,
            answer_bytes: 1,
        };
        tool.command(&[], &[])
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
        let NoAnswer { why, is_stopped } = run(body).expect_err(body);
        assert!(why.contains(words) && why.contains("`t.elf`"), "{why}");
        assert!(!is_stopped, "{why}");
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

const FILES: usize = 24;

/// Enough work that a signal meets the tool in the middle.
fn much_work(dir: &Path) -> Vec<String> {
    let text = |i| -> String { (0..2000).map(|k| format!("let  a{i}_{k} = 1\n")).collect() };
    let all: Vec<String> = (0..FILES).map(text).collect();
    for (i, text) in all.iter().enumerate() {
        std::fs::write(dir.join(format!("f{i:02}.mind")), text).expect("write");
    }
    all
}

/// `mindc fmt FORM` in `dir`, with its tool stopped as soon as `is_midway` says so.
fn midway(
    dir: &Path,
    form: &[&str],
    set: impl FnOnce(&mut Command),
    is_midway: impl Fn(i32) -> bool,
) -> (std::process::Child, i32) {
    let mut child = start(dir, form, None, set);
    drop(child.stdin.take());
    let tool = tool_of(child.id());
    until(|| is_midway(tool));
    send(tool, libc::SIGSTOP);
    (child, tool)
}

fn send(tool: i32, signal: i32) {
    // SAFETY: the process is a child of `mindc`, which has not reaped it.
    assert_eq!(unsafe { libc::kill(tool, signal) }, 0);
}

/// A signal of the system, as at a memory limit, leaves the run to the formatter in Rust: each
/// file has its new text then. A signal of the user ends the command.
#[test]
fn a_signal_in_the_middle_loses_no_file() {
    let _alone = alone();
    let run = |signal| {
        let dir = tempfile::tempdir().expect("tempdir");
        // A left file of a killed run is no trouble, and it stays.
        let left = dir.path().join(".mind-fmt.0.tmp");
        std::fs::write(&left, "left").expect("write");
        let old = much_work(dir.path());
        let texts = || -> Vec<String> {
            let name = |i| dir.path().join(format!("f{i:02}.mind"));
            (0..FILES).map(|i| read(&name(i))).collect()
        };
        let is_midway = |_| texts()[0] != old[0];
        let (child, tool) = midway(dir.path(), &["."], |_| {}, is_midway);
        assert_eq!(texts()[FILES - 1], old[FILES - 1], "the run is over");
        send(tool, signal);
        // A stopped process gets each other signal only when it goes on.
        if signal != libc::SIGKILL {
            send(tool, libc::SIGCONT);
        }
        let out = child.wait_with_output().expect("wait");
        assert!(out.stdout.is_empty() && read(&left) == "left");
        let new: Vec<_> = old.iter().map(|t| t.replace("let  a", "let a")).collect();
        let now = texts();
        for i in 0..FILES {
            assert!(now[i] == old[i] || now[i] == new[i], "file {i} is half");
        }
        (out.status.code(), out.stderr, now == new)
    };
    for (signal, words) in [
        (libc::SIGKILL, "signal 9 (SIGKILL)"),
        (libc::SIGSEGV, "signal 11 (SIGSEGV)"),
    ] {
        let (code, err, is_done) = run(signal);
        assert_eq!(rest_after_warning(&err, words), "");
        assert!(code == Some(0) && is_done, "{words}");
    }
    for signal in [libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        let (code, err, is_done) = run(signal);
        let err = String::from_utf8_lossy(&err).into_owned();
        assert!(code == Some(1) && !is_done, "{err}");
        assert!(
            err.starts_with("error[fmt]: the MIND tool `fmt.elf` did not come to its end")
                && err.contains(&format!("terminated by signal {signal} "))
                && err.lines().count() == 1,
            "{err}"
        );
    }
}

/// The tool printed a part of the difference before its end. The user gets the whole one, once.
#[test]
fn the_output_of_a_run_that_changed_hands_is_one_piece() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    much_work(dir.path());
    let want = fmt(dir.path(), &["--diff", "."], Some("compare"), "");
    let has_printed = |tool| {
        let io = std::fs::read_to_string(format!("/proc/{tool}/io")).unwrap_or_default();
        io.contains("wchar: ") && !io.contains("wchar: 0\n")
    };
    let (child, tool) = midway(dir.path(), &["--diff", "."], |_| {}, has_printed);
    send(tool, libc::SIGKILL);
    let out = child.wait_with_output().expect("wait");
    assert_eq!(rest_after_warning(&out.stderr, "SIGKILL"), "");
    assert_eq!(out.status, want.status);
    assert!(out.stdout == want.stdout, "{} bytes", out.stdout.len());
}

#[test]
fn the_tool_ends_with_mindc() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let temp = tempfile::tempdir().expect("tempdir");
    much_work(dir.path());
    // From the temporary folder, so that the test sees what a kill leaves there.
    let set = |cmd: &mut Command| {
        cmd.env("TMPDIR", temp.path());
        refuse_memory(cmd);
    };
    let (mut child, tool) = midway(dir.path(), &["--check", "."], set, |_| true);
    let runs = || Path::new(&format!("/proc/{tool}/exe")).exists();
    // The folder of the image goes away while the tool runs, so a kill of `mindc` leaves nothing.
    let left = || std::fs::read_dir(temp.path()).expect("read").count();
    until(|| left() == 0);
    assert!(runs() && left() == 0);
    child.kill().expect("kill");
    child.wait().expect("wait");
    until(|| !runs());
    assert!(!runs(), "the tool goes on without mindc");
    assert_eq!(left(), 0);
}

/// Wait until `done`, 60 s at most.
fn until(done: impl Fn() -> bool) {
    let start = std::time::Instant::now();
    while !done() && start.elapsed().as_secs() < 60 {
        std::thread::sleep(std::time::Duration::from_millis(1));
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
        out.status.code() == Some(1)
            && err.starts_with("error[fmt]: failed to write stdout: Broken pipe"),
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
    let most = 800 << 10;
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
