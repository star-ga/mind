// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `std.process` in executables built by `mindc build`: the child handle of a
//! spawn that made no process, whose child is collected or whose pid is no child
//! of the process, and the descriptors a captured child leaves behind in the
//! parent.
//!
//! Each case builds a real project that imports the module, runs the
//! executable, and reads its exit code (42 = every check inside passed; any
//! other value names the check that failed, see the program text). A handle
//! that must be refused gets signal 0 only (`kill` checks the target set and
//! sends nothing), or the test preloads a `kill` that sends nothing.

#![cfg(all(
    target_os = "linux",
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
mod std_entropy_dns_support;

use std::time::Duration;
use std_entropy_dns_support::{build_exe, emit_shim, run};

/// A NUL-terminated copy of a String literal (a program name or argument).
const CSTR_FN: &str = r#"fn cs(s: String) -> i64 {
    let n: i64 = s.len;
    let p: i64 = __mind_alloc(n + 1);
    let mut i: i64 = 0;
    while i < n {
        __mind_store_i8(p + i, __mind_load_i8(s.addr + i));
        i = i + 1;
    }
    __mind_store_i8(p + n, 0);
    p
}
"#;

/// `proc_kill` on the handle of a spawn that made no process (pid -1), or on
/// a handle whose pid is 0, must not reach `kill`. 10..15 = a control failed
/// (15: a live child was not reachable); 100 + mask = the calls that reached
/// `kill` anyway (1 spawn, 2 spawn_capture, 4 pid 0).
const KILL_MAIN: &str = r#"import std.process;

extern "C" {
    unsafe fn getrlimit(resource: i32, rlim: *mut u8) -> i32;
    unsafe fn setrlimit(resource: i32, rlim: *const u8) -> i32;
}

fn main() -> i64 {
    let argv: i64 = __mind_alloc(8);
    __mind_store_i64(argv, cs("5"));
    let live: i64 = spawn(cs("sleep"), argv, 1);
    if child_pid(live) <= 0 {
        return 10;
    }
    let reached: i64 = proc_kill(live, 0);
    let _ = proc_kill(live, 9);
    let _ = wait(live);
    if reached != 1 {
        return 15;
    }
    let prog: i64 = cs("true");
    // 7 = RLIMIT_NOFILE. A soft limit of 0 leaves no descriptor for a pipe.
    let rl: i64 = __mind_alloc(16);
    if getrlimit(7 as i32, rl as *mut u8) != 0 {
        return 11;
    }
    __mind_store_i64(rl, 0);
    if setrlimit(7 as i32, rl as *const u8) != 0 {
        return 12;
    }
    let a: i64 = spawn(prog, 0, 0);
    if child_pid(a) != 0 - 1 {
        return 13;
    }
    let b: i64 = spawn_capture(prog, 0, 0);
    if child_pid(b) != 0 - 1 {
        return 14;
    }
    let mut mask: i64 = 0;
    if proc_kill(a, 0) != 0 {
        mask = mask + 1;
    }
    if proc_kill(b, 0) != 0 {
        mask = mask + 2;
    }
    __mind_store_i64(a, 0);
    if proc_kill(a, 0) != 0 {
        mask = mask + 4;
    }
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

/// After a wait collected the child, its pid can belong to another process: the
/// pid of a second, live child stands in for it. 10/11 = a control failed;
/// 100 + mask: 1 = the signal went out, 2 = the second wait did not give ECHILD,
/// 4/8/16/32 = a running or a stopped child was taken for a collected one.
const COLLECTED_MAIN: &str = r#"import std.process;

fn main() -> i64 {
    let argv: i64 = __mind_alloc(8);
    __mind_store_i64(argv, cs("5"));
    let live: i64 = spawn(cs("sleep"), argv, 1);
    if child_pid(live) <= 0 {
        return 10;
    }
    let used: i64 = spawn(cs("true"), 0, 0);
    let first: i64 = wait(used);
    if exit_error(first) != 0 {
        return 11;
    }
    __mind_store_i64(used, child_pid(live));
    let mut mask: i64 = 0;
    if proc_kill(used, 0) != 0 {
        mask = mask + 1;
    }
    // 1 = WNOHANG, 2 = WUNTRACED; 19 = SIGSTOP.
    let second: i64 = wait_flags(used, 1);
    if exit_error(second) != 10 {
        mask = mask + 2;
    }
    let running: i64 = wait_flags(live, 1);
    if exit_error(running) != 0 - 1 {
        mask = mask + 4;
    }
    if proc_kill(live, 19) != 1 {
        mask = mask + 8;
    }
    let stopped: i64 = wait_flags(live, 2);
    if exit_stopped(stopped) != 1 {
        mask = mask + 16;
    }
    let _ = proc_kill(live, 9);
    let ended: i64 = wait(live);
    if exit_signal(ended) != 9 {
        mask = mask + 32;
    }
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

/// Processes that are no child, or no child any more: its first lines name the
/// checks. [`KILL_SHIM`] stands in for the `kill` of the C library.
const OWN_CHILD_MAIN: &str = include_str!("std_process_own_child.mind");
const KILL_SHIM: &str = "pub fn kill(pid: i64, sig: i64) -> i64 {\n    return 0;\n}\n";

/// The parent ends of a captured child must be close-on-exec, so a second
/// captured child does not hold the first one's stdin open. 10/11 = a spawn
/// failed; 100 + mask: 1/2/4 = the stdin/stdout/stderr end lacks
/// FD_CLOEXEC, 8 = `cat` did not exit 0.
const FD_MAIN: &str = r#"import std.process;

extern "C" {
    unsafe fn close(fd: i32) -> i32;
    unsafe fn fcntl(fd: i32, cmd: i32, arg: i64) -> i32;
}

fn cloexec(fd: i64) -> i64 {
    // 1 = F_GETFD; bit 0 = FD_CLOEXEC.
    let f: i64 = fcntl(fd as i32, 1 as i32, 0) as i64;
    if f < 0 {
        return 0 - 1;
    }
    f & 1
}

fn main() -> i64 {
    let a: i64 = spawn_capture(cs("cat"), 0, 0);
    if child_pid(a) <= 0 {
        return 10;
    }
    let mut mask: i64 = 0;
    if cloexec(child_stdin(a)) != 1 {
        mask = mask + 1;
    }
    if cloexec(child_stdout(a)) != 1 {
        mask = mask + 2;
    }
    if cloexec(child_stderr(a)) != 1 {
        mask = mask + 4;
    }
    let argv: i64 = __mind_alloc(8);
    __mind_store_i64(argv, cs("5"));
    let b: i64 = spawn_capture(cs("sleep"), argv, 1);
    if child_pid(b) <= 0 {
        return 11;
    }
    let _ = close(child_stdin(a) as i32);
    let st: i64 = wait(a);
    if exit_code(st) != 0 {
        mask = mask + 8;
    }
    let _ = proc_kill(b, 9);
    let _ = wait(b);
    if mask != 0 {
        return 100 + mask;
    }
    return 42;
}
"#;

/// With descriptor 0 closed, the stdin pipe of a captured child takes it, so
/// the child's read end is already descriptor 0 and needs no `dup2`. It must
/// still survive `exec`. 10/11 = the spawn failed; 12 = the write failed;
/// 13 = `cat` echoed a different byte count; 14 = wrong bytes; 15 = bad exit.
const STDIN_CLOSED_MAIN: &str = r#"import std.process;

extern "C" {
    unsafe fn close(fd: i32) -> i32;
    unsafe fn read(fd: i32, buf: *mut u8, count: i64) -> i64;
    unsafe fn write(fd: i32, buf: *const u8, count: i64) -> i64;
}

fn main() -> i64 {
    let _ = close(0 as i32);
    let a: i64 = spawn_capture(cs("cat"), 0, 0);
    if child_pid(a) <= 0 {
        return 10;
    }
    if child_exec_errno(a) != 0 {
        return 11;
    }
    let msg: i64 = cs("hi");
    if write(child_stdin(a) as i32, msg as *const u8, 2) != 2 {
        return 12;
    }
    let _ = close(child_stdin(a) as i32);
    let buf: i64 = __mind_alloc(16);
    let n: i64 = read(child_stdout(a) as i32, buf as *mut u8, 16);
    let st: i64 = wait(a);
    if n != 2 {
        return 13;
    }
    if __mind_load_i8(buf) != 104 {
        return 14;
    }
    if exit_code(st) != 0 {
        return 15;
    }
    return 42;
}
"#;

fn program(main: &str) -> String {
    format!("{main}\n{CSTR_FN}")
}

#[test]
fn proc_kill_refuses_a_handle_without_a_child() {
    let Some(exe) = build_exe("std_process_kill_run", &program(KILL_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(
        run(&exe, None, limit).0,
        42,
        "proc_kill reached kill() for pid -1 or 0, or a control failed"
    );
}

#[test]
fn a_collected_child_gets_no_signal_and_no_second_wait() {
    let Some(exe) = build_exe("std_process_collected_run", &program(COLLECTED_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(
        run(&exe, None, limit).0,
        42,
        "a collected child was signalled or waited for, or a control failed"
    );
}

#[test]
fn proc_kill_signals_only_a_child_of_this_process() {
    let target = "std_process_own_child_run";
    let Some(exe) = build_exe(target, OWN_CHILD_MAIN) else {
        return;
    };
    let dir = common::scratch_dir("std_process_kill_shim");
    let src = common::scratch_src_in(&dir, "kill_shim.mind", KILL_SHIM);
    let shim = emit_shim(&dir, "kill_shim", &src);
    assert_eq!(
        run(&exe, Some(&shim), Duration::from_secs(30)).0,
        42,
        "100 + mask: the checks that failed, see tests/std_process_own_child.mind"
    );
}

#[test]
fn capture_ends_do_not_reach_the_next_child() {
    let Some(exe) = build_exe("std_process_cloexec_run", &program(FD_MAIN)) else {
        return;
    };
    let (code, took) = run(&exe, None, Duration::from_secs(30));
    assert_eq!(
        code, 42,
        "a parent capture end is inherited by the next child"
    );
    // The second child sleeps 5 s. If it held the first child's stdin, `cat`
    // would see end of file only when the sleep ended.
    assert!(took < Duration::from_secs(3), "cat waited {took:?} for EOF");
}

#[test]
fn capture_works_when_descriptor_zero_is_free() {
    let Some(exe) = build_exe("std_process_fd0_run", &program(STDIN_CLOSED_MAIN)) else {
        return;
    };
    let limit = Duration::from_secs(30);
    assert_eq!(
        run(&exe, None, limit).0,
        42,
        "the child lost its stdin when the pipe end was already descriptor 0"
    );
}
