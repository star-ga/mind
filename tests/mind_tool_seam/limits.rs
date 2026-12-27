// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The time limit and the size limit hold for each tool.

use super::support::{alone, row, script};
use libmind::build::native_bridge::tool::Tool;
use std::process::Command;
use std::time::Instant;

/// The error of `text` with the time limit 1 s; the run must end soon after the limit.
fn ended(text: &str, want: &[&str]) {
    let start = Instant::now();
    let err = script(text, 1, 4096).expect_err(text);
    for part in want {
        assert!(err.contains(part), "`{text}`: {err}");
    }
    assert!(start.elapsed().as_secs() < 20, "`{text}` was not ended");
}

#[test]
fn a_tool_that_hangs_crashes_or_prints_too_much_is_an_error() {
    let _alone = alone();
    let fails = ended;
    let hang = ["SIGALRM", "limit 1 s"];
    fails("exec /bin/sleep 60", &hang);
    fails("exec 0<&-; exec /bin/sleep 60", &hang);
    fails("cat >/dev/null; while :; do :; done", &hang);
    fails("cat >/dev/null; kill -SEGV $$", &["SIGSEGV"]);
    fails("cat >/dev/null; echo why >&2; exit 3", &["status 3", "why"]);
    fails("exit 0", &["exited with status 0"]);
    fails(
        "cat >/dev/null; exec /usr/bin/yes",
        &["more than 4096 bytes"],
    );
    let zeros = "cat >/dev/null; exec /usr/bin/head -c 4097 /dev/zero";
    fails(zeros, &["more than 4096 bytes"]);
}

/// The numbers of docs/mind-tools.md, as the tool itself sees them: `ulimit` counts KiB.
#[test]
fn a_tool_has_the_documented_limits() {
    let _alone = alone();
    let docs = include_str!("../../docs/mind-tools.md");
    assert!(docs.contains("an address space of 1,280 MiB (`RLIMIT_AS`)"));
    assert!(docs.contains("600 s of processor time and 4 GiB of address space"));
    let shown = script("cat >/dev/null; ulimit -v >&2; exit 3", 20, 4096).expect_err("status 3");
    assert!(shown.trim_end().ends_with(" 1310720"), "{shown}");
    // The shell itself is the image: a script has no file to read when the image is in memory.
    let shell = std::fs::read("/bin/sh").expect("read the shell");
    let manifest = row("sh", &shell);
    let command = |text: &str| {
        let tool = Tool {
            file: "sh",
            image: &shell,
            manifest: &manifest,
            seconds: 20,
            answer_bytes: 1,
        };
        tool.command(&["-c".into(), text.into()], &[])
    };
    let is =
        |what: &str, number: u32| command(&format!("[ $(ulimit {what}) = {number} ]; exit $?"));
    assert_eq!(is("-v", 4 << 20), Ok(0));
    assert_eq!(is("-t", 600), Ok(0));
    assert_eq!(is("-t", 601), Ok(1), "the control");
}

#[test]
fn the_time_limit_reaches_a_tool_when_the_caller_blocks_or_ignores_the_signal() {
    let _alone = alone();
    // SAFETY: the set is initialized, and both changes are undone below.
    let (mut alarm, mut old): (libc::sigset_t, libc::sigset_t) = unsafe { std::mem::zeroed() };
    unsafe {
        libc::sigemptyset(&mut alarm);
        libc::sigaddset(&mut alarm, libc::SIGALRM);
        libc::pthread_sigmask(libc::SIG_BLOCK, &alarm, &mut old);
    }
    // Positive control: a child of this thread has the signal blocked (bit 13 of the mask).
    let status = Command::new("/bin/cat").arg("/proc/self/status").output();
    let status = String::from_utf8(status.expect("cat").stdout).expect("UTF-8");
    assert!(status.contains("SigBlk:\t0000000000002000"), "{status}");
    ended("exec /bin/sleep 60", &["SIGALRM", "limit 1 s"]);
    unsafe { libc::pthread_sigmask(libc::SIG_SETMASK, &old, std::ptr::null_mut()) };
    let handler = unsafe { libc::signal(libc::SIGALRM, libc::SIG_IGN) };
    ended("exec /bin/sleep 60", &["SIGALRM", "limit 1 s"]);
    unsafe { libc::signal(libc::SIGALRM, handler) };
}

#[test]
fn a_tool_that_is_stopped_ends_at_the_limit() {
    let _alone = alone();
    let killed = ["did not end, so mindc ended it", "limit 1 s"];
    // It never reads its request, it read all of it, it closed its outputs, and another process
    // holds its pipes.
    ended("kill -STOP $$", &killed);
    ended("cat >/dev/null; kill -STOP $$", &killed);
    ended("cat >/dev/null; exec >&- 2>&-; kill -STOP $$", &killed);
    ended("/bin/sleep 40 & kill -STOP $$", &killed);
}

#[test]
fn a_tool_that_prints_too_much_loses_its_pipe() {
    let _alone = alone();
    let dir = tempfile::tempdir().expect("tempdir");
    let mark = dir.path().join("printed all");
    // 60 parts of 5,000 bytes, one each 0.1 s: the reader takes 4,097 bytes and closes the pipe.
    let text = format!(
        "cat >/dev/null; for i in $(seq 60); do head -c 5000 /dev/zero || exit 1; sleep 0.1; done; : > '{}'",
        mark.display()
    );
    let path = "PATH=/usr/bin:/bin; export PATH; ";
    let err = script(&format!("{path}{text}"), 60, 4096).expect_err("too much");
    assert!(err.contains("more than 4096 bytes"), "{err}");
    assert!(!mark.exists(), "the tool wrote its whole answer");
}
