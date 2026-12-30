// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A build that keeps its file starts no compiler, also none beside its checks.

use crate::place::{PROGRAM, Place, started};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::Command;

/// The kernel ends `mindc` with SIGSYS at the call that would start another process. Threads start. No
/// clock and no look at /proc is a part of it, so a compiler that ends at once is seen too.
fn ends_at_a_process(mindc: &mut Command) -> &mut Command {
    let step = |code: u32, k: u32, jt, jf| libc::sock_filter {
        code: u16::try_from(code).expect("a code"),
        jt,
        jf,
        k,
    };
    let load = |at| step(libc::BPF_LD | libc::BPF_W | libc::BPF_ABS, at, 0, 0);
    let is = |k: u32, jt, jf| step(libc::BPF_JMP | libc::BPF_JEQ | libc::BPF_K, k, jt, jf);
    let has = |k: u32, jt, jf| step(libc::BPF_JMP | libc::BPF_JSET | libc::BPF_K, k, jt, jf);
    let gives = |k: u32| step(libc::BPF_RET | libc::BPF_K, k, 0, 0);
    let call = |number: libc::c_long| u32::try_from(number).expect("a number");
    let no_clone3 = libc::SECCOMP_RET_ERRNO | u32::try_from(libc::ENOSYS).expect("a number");
    let filter = [
        load(0), // the number of the call
        is(call(libc::SYS_clone3), 6, 0),
        is(call(libc::SYS_fork), 6, 0),
        is(call(libc::SYS_vfork), 5, 0),
        is(call(libc::SYS_clone), 0, 2),
        load(16), // its first argument, the flags
        has(u32::try_from(libc::CLONE_THREAD).expect("a flag"), 0, 2),
        gives(libc::SECCOMP_RET_ALLOW),
        gives(no_clone3), // its flags stand in memory: the C library then takes `clone`
        gives(libc::SECCOMP_RET_KILL_PROCESS),
    ];
    // SAFETY: two system calls on a filter that the closure owns.
    unsafe {
        mindc.pre_exec(move || {
            let program = libc::sock_fprog {
                len: filter.len() as libc::c_ushort,
                filter: filter.as_ptr().cast_mut(),
            };
            let mode = libc::SECCOMP_MODE_FILTER;
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                || libc::prctl(libc::PR_SET_SECCOMP, mode, &raw const program) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        })
    }
}

// Mutant: the compiler starts beside the checks before the record is asked.
#[test]
fn a_kept_build_starts_no_process() {
    let place = Place::new();
    place.builds_after("the first build", &[]);
    for options in [&[][..], &["--verbose"]] {
        let kept = started(ends_at_a_process(&mut place.command(options)));
        let text = String::from_utf8_lossy(&kept.stderr);
        assert!(
            kept.status.success(),
            "{options:?}: {}: {text}",
            kept.status
        );
        assert!(text.contains("native: kept "), "{options:?}: {text}");
    }
    // The control: the same filter ends a build, with the compiler beside the checks and behind them.
    place.write("main.mind", &PROGRAM.replace('3', "4"));
    for beside in ["on", "off"] {
        let mut build = place.command(&[]);
        let ended = started(ends_at_a_process(build.env("MINDC_NATIVE_BESIDE", beside)));
        assert_eq!(ended.status.signal(), Some(libc::SIGSYS), "{beside}");
    }
}
