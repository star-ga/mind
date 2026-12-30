// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! How the native compiler and the tools start.

use std::io;
use std::path::Path;
use std::process::{Child, Command, Stdio};

use crate::build::native_bridge::seed;

/// The command of the native compiler `elf`. To learn where it runs, it asks the system for a name
/// that no folder has, up to some 10,000 times, and the folder of the user can be on a slow drive.
/// It reads its input and writes its output only, so it runs in `/`. The folder stays when `/`
/// cannot be entered, and for a compiler of `MINDC_NATIVE_ELF`.
pub(in crate::build::native_bridge) fn compiler(elf: &Path) -> Command {
    let mut cmd = crate::project::child_env::command(elf);
    #[cfg(unix)]
    if elf.is_absolute() && std::env::var_os(seed::OVERRIDE).is_none() {
        use std::os::unix::process::CommandExt as _;
        let enter = || {
            // SAFETY: `chdir` is async-signal-safe, and the name is a C string.
            let _ = unsafe { libc::chdir(c"/".as_ptr()) };
            Ok(())
        };
        // SAFETY: `enter` makes this one call.
        unsafe { cmd.pre_exec(enter) };
    }
    cmd
}

/// Start `cmd` with a pipe at its stdin, stdout and stderr.
pub(in crate::build::native_bridge) fn spawn_piped(mut cmd: Command) -> io::Result<Child> {
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
}

/// The kernel ends the program of `cmd` when the thread that starts it ends.
#[cfg(target_os = "linux")]
pub(in crate::build::native_bridge) fn ends_with_mindc(cmd: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    let parent = std::process::id();
    // SAFETY: `prctl`, `getppid` and the error values are async-signal-safe.
    unsafe {
        cmd.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            // `mindc` can have ended before the line above.
            if libc::getppid() as u32 != parent {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}
