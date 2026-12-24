// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! How a child process ended, as an exit code and as text.

use super::Reaped;
use std::process::ExitStatus;

/// Exit code the bridge reports for this outcome: the child's own nonzero
/// status, `128 + signo` for a signal death, and `fallback` when the child
/// "succeeded" or its status is unknown (the run still failed).
pub fn exit_code_for(status: &ExitStatus, fallback: i32) -> i32 {
    if let Some(code) = status.code() {
        return if code == 0 { fallback } else { code };
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(sig) = status.signal() {
            return 128 + sig;
        }
    }
    fallback
}

/// Human description of how the process ended, e.g. `exited with status 3`
/// or `terminated by signal 11 (SIGSEGV), core dumped`.
pub fn describe_status(status: &ExitStatus) -> String {
    if let Some(code) = status.code() {
        return format!("exited with status {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt as _;
        if let Some(sig) = status.signal() {
            let name = signal_name(sig)
                .map(|n| format!(" ({n})"))
                .unwrap_or_default();
            let core = if status.core_dumped() {
                ", core dumped"
            } else {
                ""
            };
            return format!("terminated by signal {sig}{name}{core}");
        }
    }
    format!("ended with an unrecognized status ({status})")
}

/// Describe the reaped outcome as one line.
pub fn describe_reaped(reaped: &Reaped) -> String {
    match reaped {
        Reaped::Exited(status) => describe_status(status),
        Reaped::KilledAfterGrace { grace, status } => format!(
            "did not exit within {} ms after the stream failure; killed with SIGKILL and \
             reaped: {}",
            grace.as_millis(),
            describe_status(status)
        ),
        Reaped::WaitFailed(e) => format!("could not be reaped: {e}"),
    }
}

/// Signal names for the numbering this target actually uses. Only numbers
/// whose meaning is certain are named; anything else is reported by number.
#[cfg(unix)]
pub fn signal_name(sig: i32) -> Option<&'static str> {
    // Fixed by POSIX/XSI or identical on every Unix this crate targets.
    let common = match sig {
        1 => Some("SIGHUP"),
        2 => Some("SIGINT"),
        3 => Some("SIGQUIT"),
        4 => Some("SIGILL"),
        5 => Some("SIGTRAP"),
        6 => Some("SIGABRT"),
        8 => Some("SIGFPE"),
        9 => Some("SIGKILL"),
        11 => Some("SIGSEGV"),
        13 => Some("SIGPIPE"),
        14 => Some("SIGALRM"),
        15 => Some("SIGTERM"),
        _ => None,
    };
    common.or_else(|| platform_signal_name(sig))
}

/// The generic Linux numbering (x86, Arm, RISC-V; not MIPS/SPARC).
#[cfg(all(
    target_os = "linux",
    not(any(
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "sparc",
        target_arch = "sparc64"
    ))
))]
fn platform_signal_name(sig: i32) -> Option<&'static str> {
    match sig {
        7 => Some("SIGBUS"),
        10 => Some("SIGUSR1"),
        12 => Some("SIGUSR2"),
        16 => Some("SIGSTKFLT"),
        17 => Some("SIGCHLD"),
        18 => Some("SIGCONT"),
        19 => Some("SIGSTOP"),
        20 => Some("SIGTSTP"),
        21 => Some("SIGTTIN"),
        22 => Some("SIGTTOU"),
        23 => Some("SIGURG"),
        24 => Some("SIGXCPU"),
        25 => Some("SIGXFSZ"),
        26 => Some("SIGVTALRM"),
        27 => Some("SIGPROF"),
        28 => Some("SIGWINCH"),
        29 => Some("SIGIO"),
        30 => Some("SIGPWR"),
        31 => Some("SIGSYS"),
        _ => None,
    }
}

/// Other Unix numberings differ above the common set; report those by number.
#[cfg(all(
    unix,
    not(all(
        target_os = "linux",
        not(any(
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64"
        ))
    ))
))]
fn platform_signal_name(_sig: i32) -> Option<&'static str> {
    None
}
